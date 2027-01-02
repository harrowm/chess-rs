//! Combinatorial position indexing for 3–7 piece Syzygy tables (piece-only and pawnful).
//!
//! All lookup tables (`BINOMIAL`, `PAWN_IDX`, `PAWN_FACTOR_FILE`) are computed at compile time
//! in `const fn` — zero runtime initialization, zero `static mut`, zero `unsafe`.

use crate::types::SyzygyError;

/// Sign of `rank - file` for each square (`0` on main diagonal a1-h8, `< 0` below, `> 0` above).
#[rustfmt::skip]
const OFF_DIAG: [i8; 64] = [
    0, -1, -1, -1, -1, -1, -1, -1,
    1,  0, -1, -1, -1, -1, -1, -1,
    1,  1,  0, -1, -1, -1, -1, -1,
    1,  1,  1,  0, -1, -1, -1, -1,
    1,  1,  1,  1,  0, -1, -1, -1,
    1,  1,  1,  1,  1,  0, -1, -1,
    1,  1,  1,  1,  1,  1,  0, -1,
    1,  1,  1,  1,  1,  1,  1,  0,
];

/// Maps each square to its canonical 10-square triangle index (`0..10`) under 8-fold board symmetry.
#[rustfmt::skip]
const TRIANGLE: [u8; 64] = [
    6, 0, 1, 2, 2, 1, 0, 6,
    0, 7, 3, 4, 4, 3, 7, 0,
    1, 3, 8, 5, 5, 8, 3, 1,
    2, 4, 5, 9, 9, 5, 4, 2,
    2, 4, 5, 9, 9, 5, 4, 2,
    1, 3, 8, 5, 5, 8, 3, 1,
    0, 7, 3, 4, 4, 3, 7, 0,
    6, 0, 1, 2, 2, 1, 0, 6,
];

/// Reflects a square across the a1-h8 diagonal (swaps file and rank).
#[rustfmt::skip]
const FLIP_DIAG: [u8; 64] = [
    0,  8, 16, 24, 32, 40, 48, 56,
    1,  9, 17, 25, 33, 41, 49, 57,
    2, 10, 18, 26, 34, 42, 50, 58,
    3, 11, 19, 27, 35, 43, 51, 59,
    4, 12, 20, 28, 36, 44, 52, 60,
    5, 13, 21, 29, 37, 45, 53, 61,
    6, 14, 22, 30, 38, 46, 54, 62,
    7, 15, 23, 31, 39, 47, 55, 63,
];

/// Compact index of off-diagonal squares in the lower triangle (`0..28`) and diagonal (`28..36`).
#[rustfmt::skip]
const LOWER: [u8; 64] = [
    28,  0,  1,  2,  3,  4,  5,  6,
     0, 29,  7,  8,  9, 10, 11, 12,
     1,  7, 30, 13, 14, 15, 16, 17,
     2,  8, 13, 31, 18, 19, 20, 21,
     3,  9, 14, 18, 32, 22, 23, 24,
     4, 10, 15, 19, 22, 33, 25, 26,
     5, 11, 16, 20, 23, 25, 34, 27,
     6, 12, 17, 21, 24, 26, 27, 35,
];

/// Diagonal index (`0..8` on a1-h8, `8..16` on h1-a8).
#[rustfmt::skip]
const DIAG: [u8; 64] = [
     0,  0,  0,  0,  0,  0,  0,  8,
     0,  1,  0,  0,  0,  0,  9,  0,
     0,  0,  2,  0,  0, 10,  0,  0,
     0,  0,  0,  3, 11,  0,  0,  0,
     0,  0,  0, 12,  4,  0,  0,  0,
     0,  0, 13,  0,  0,  5,  0,  0,
     0, 14,  0,  0,  0,  0,  6,  0,
    15,  0,  0,  0,  0,  0,  0,  7,
];

/// File-major flap mapping (`a2..d7` -> `0..24`, symmetric across files a-d / e-h).
#[rustfmt::skip]
const FLAP_FILE: [u8; 64] = [
    0,  0,  0,  0,  0,  0,  0, 0,
    0,  6, 12, 18, 18, 12,  6, 0,
    1,  7, 13, 19, 19, 13,  7, 1,
    2,  8, 14, 20, 20, 14,  8, 2,
    3,  9, 15, 21, 21, 15,  9, 3,
    4, 10, 16, 22, 22, 16, 10, 4,
    5, 11, 17, 23, 23, 17, 11, 5,
    0,  0,  0,  0,  0,  0,  0, 0,
];

/// Ordering of secondary pawns for file-encoded pawnful tables.
#[rustfmt::skip]
const PAWN_TWIST_FILE: [u8; 64] = [
     0,  0,  0,  0,  0,  0,  0,  0,
    47, 35, 23, 11, 10, 22, 34, 46,
    45, 33, 21,  9,  8, 20, 32, 44,
    43, 31, 19,  7,  6, 18, 30, 42,
    41, 29, 17,  5,  4, 16, 28, 40,
    39, 27, 15,  3,  2, 14, 26, 38,
    37, 25, 13,  1,  0, 12, 24, 36,
     0,  0,  0,  0,  0,  0,  0,  0,
];

/// Maps `(triangle(king1), king2)` to a compact `0..462` king-pair index (`-1` = adjacent/illegal).
#[rustfmt::skip]
const KK_IDX: [[i16; 64]; 10] = [
    [
        -1, -1, -1,  0,  1,  2,  3,  4,
        -1, -1, -1,  5,  6,  7,  8,  9,
        10, 11, 12, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32, 33,
        34, 35, 36, 37, 38, 39, 40, 41,
        42, 43, 44, 45, 46, 47, 48, 49,
        50, 51, 52, 53, 54, 55, 56, 57,
    ],
    [
         58,  -1,  -1,  -1,  59,  60,  61,  62,
         63,  -1,  -1,  -1,  64,  65,  66,  67,
         68,  69,  70,  71,  72,  73,  74,  75,
         76,  77,  78,  79,  80,  81,  82,  83,
         84,  85,  86,  87,  88,  89,  90,  91,
         92,  93,  94,  95,  96,  97,  98,  99,
        100, 101, 102, 103, 104, 105, 106, 107,
        108, 109, 110, 111, 112, 113, 114, 115,
    ],
    [
        116, 117,  -1,  -1,  -1, 118, 119, 120,
        121, 122,  -1,  -1,  -1, 123, 124, 125,
        126, 127, 128, 129, 130, 131, 132, 133,
        134, 135, 136, 137, 138, 139, 140, 141,
        142, 143, 144, 145, 146, 147, 148, 149,
        150, 151, 152, 153, 154, 155, 156, 157,
        158, 159, 160, 161, 162, 163, 164, 165,
        166, 167, 168, 169, 170, 171, 172, 173,
    ],
    [
        174,  -1,  -1,  -1, 175, 176, 177, 178,
        179,  -1,  -1,  -1, 180, 181, 182, 183,
        184,  -1,  -1,  -1, 185, 186, 187, 188,
        189, 190, 191, 192, 193, 194, 195, 196,
        197, 198, 199, 200, 201, 202, 203, 204,
        205, 206, 207, 208, 209, 210, 211, 212,
        213, 214, 215, 216, 217, 218, 219, 220,
        221, 222, 223, 224, 225, 226, 227, 228,
    ],
    [
        229, 230,  -1,  -1,  -1, 231, 232, 233,
        234, 235,  -1,  -1,  -1, 236, 237, 238,
        239, 240,  -1,  -1,  -1, 241, 242, 243,
        244, 245, 246, 247, 248, 249, 250, 251,
        252, 253, 254, 255, 256, 257, 258, 259,
        260, 261, 262, 263, 264, 265, 266, 267,
        268, 269, 270, 271, 272, 273, 274, 275,
        276, 277, 278, 279, 280, 281, 282, 283,
    ],
    [
        284, 285, 286, 287, 288, 289, 290, 291,
        292, 293,  -1,  -1,  -1, 294, 295, 296,
        297, 298,  -1,  -1,  -1, 299, 300, 301,
        302, 303,  -1,  -1,  -1, 304, 305, 306,
        307, 308, 309, 310, 311, 312, 313, 314,
        315, 316, 317, 318, 319, 320, 321, 322,
        323, 324, 325, 326, 327, 328, 329, 330,
        331, 332, 333, 334, 335, 336, 337, 338,
    ],
    [
         -1,  -1, 339, 340, 341, 342, 343, 344,
         -1,  -1, 345, 346, 347, 348, 349, 350,
         -1,  -1, 441, 351, 352, 353, 354, 355,
         -1,  -1,  -1, 442, 356, 357, 358, 359,
         -1,  -1,  -1,  -1, 443, 360, 361, 362,
         -1,  -1,  -1,  -1,  -1, 444, 363, 364,
         -1,  -1,  -1,  -1,  -1,  -1, 445, 365,
         -1,  -1,  -1,  -1,  -1,  -1,  -1, 446,
    ],
    [
         -1,  -1,  -1, 366, 367, 368, 369, 370,
         -1,  -1,  -1, 371, 372, 373, 374, 375,
         -1,  -1,  -1, 376, 377, 378, 379, 380,
         -1,  -1,  -1, 447, 381, 382, 383, 384,
         -1,  -1,  -1,  -1, 448, 385, 386, 387,
         -1,  -1,  -1,  -1,  -1, 449, 388, 389,
         -1,  -1,  -1,  -1,  -1,  -1, 450, 390,
         -1,  -1,  -1,  -1,  -1,  -1,  -1, 451,
    ],
    [
        452, 391, 392, 393, 394, 395, 396, 397,
         -1,  -1,  -1,  -1, 398, 399, 400, 401,
         -1,  -1,  -1,  -1, 402, 403, 404, 405,
         -1,  -1,  -1,  -1, 406, 407, 408, 409,
         -1,  -1,  -1,  -1, 453, 410, 411, 412,
         -1,  -1,  -1,  -1,  -1, 454, 413, 414,
         -1,  -1,  -1,  -1,  -1,  -1, 455, 415,
         -1,  -1,  -1,  -1,  -1,  -1,  -1, 456,
    ],
    [
        457, 416, 417, 418, 419, 420, 421, 422,
         -1, 458, 423, 424, 425, 426, 427, 428,
         -1,  -1,  -1,  -1,  -1, 429, 430, 431,
         -1,  -1,  -1,  -1,  -1, 432, 433, 434,
         -1,  -1,  -1,  -1,  -1, 435, 436, 437,
         -1,  -1,  -1,  -1,  -1, 459, 438, 439,
         -1,  -1,  -1,  -1,  -1,  -1, 460, 440,
         -1,  -1,  -1,  -1,  -1,  -1,  -1, 461,
    ],
];

/// Folds file `0..8` into `0..4` (`a/h -> 0`, `b/g -> 1`, `c/f -> 2`, `d/e -> 3`).
const FILE_TO_FILE: [u8; 8] = [0, 1, 2, 3, 3, 2, 1, 0];

const fn build_binomial() -> [[u64; 64]; 7] {
    let mut table = [[0u64; 64]; 7];
    let mut k = 0usize;
    while k < 7 {
        let mut n = 0usize;
        while n < 64 {
            if k <= n {
                let mut f = 1u64;
                let mut d = 1u64;
                let mut i = 0usize;
                while i < k {
                    f *= (n - i) as u64;
                    d *= (i + 1) as u64;
                    i += 1;
                }
                table[k][n] = f / d;
            }
            n += 1;
        }
        k += 1;
    }
    table
}

const fn build_pawn_tables() -> ([[u64; 24]; 6], [[u64; 4]; 6]) {
    let mut pawn_idx = [[0u64; 24]; 6];
    let mut pawn_factor_file = [[0u64; 4]; 6];
    let mut i = 0usize;
    while i < 6 {
        let mut s = 0u64;
        let mut j = 0usize;
        while j < 24 {
            pawn_idx[i][j] = s;
            let sq = (1 + j % 6) * 8 + (j / 6);
            s += BINOMIAL[i][PAWN_TWIST_FILE[sq] as usize];
            if (j + 1).is_multiple_of(6) {
                pawn_factor_file[i][j / 6] = s;
                s = 0;
            }
            j += 1;
        }
        i += 1;
    }
    (pawn_idx, pawn_factor_file)
}

const BINOMIAL: [[u64; 64]; 7] = build_binomial();
const PAWN_TABLES: ([[u64; 24]; 6], [[u64; 4]; 6]) = build_pawn_tables();
const PAWN_IDX_FILE: [[u64; 24]; 6] = PAWN_TABLES.0;
const PAWN_FACTOR_FILE: [[u64; 4]; 6] = PAWN_TABLES.1;

/// Returns `C(n, k)` for piece group sizing.
#[inline]
const fn subfactor(k: u64, n: u64) -> u64 {
    let mut f = n;
    let mut l = 1u64;
    let mut i = 1u64;
    while i < k {
        f *= n - i;
        l *= i + 1;
        i += 1;
    }
    f / l
}

/// Piece-ordering and combinatorial factor metadata for a single Syzygy subtable.
#[derive(Debug, Clone, Default)]
pub(crate) struct EncInfo {
    /// Syzygy piece codes (`1..=6` White, `9..=14` Black) in table encoding order.
    pub(crate) pieces: [u8; 7],
    /// Group sizes (`norm[k]` = count of identical pieces starting at `k`).
    pub(crate) norm: [u8; 7],
    /// Multiplicative radix factor for each group.
    pub(crate) factor: [u64; 7],
}

/// Table geometry needed to build `EncInfo` and encode positions.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TableLayout {
    /// Total number of pieces (`3..=7`).
    pub(crate) num_pieces: usize,
    /// True if the table contains pawns.
    pub(crate) has_pawns: bool,
    /// For piece-only tables: true if `kk_enc` (only 2 singleton piece types, i.e. the two kings).
    pub(crate) kk_enc: bool,
    /// For pawnful tables: `[leading_pawn_count, secondary_pawn_count]` (`pawns[0] <= pawns[1]` if both > 0).
    pub(crate) pawns: [usize; 2],
}

impl EncInfo {
    /// Parses piece nibbles and computes combinatorial `norm` and `factor` arrays, returning total `tb_size`.
    pub(crate) fn init(
        layout: TableLayout,
        header_bytes: &[u8],
        shift: u8,
        file_slice: usize,
    ) -> Result<(Self, u64), SyzygyError> {
        let more_pawns = layout.has_pawns && layout.pawns[1] > 0;
        let needed = layout.num_pieces + 1 + usize::from(more_pawns);
        if header_bytes.len() < needed {
            return Err(SyzygyError::CorruptTable("truncated EncInfo header".into()));
        }

        let mut ei = Self::default();
        for i in 0..layout.num_pieces {
            ei.pieces[i] = (header_bytes[i + 1 + usize::from(more_pawns)] >> shift) & 0x0f;
            if (ei.pieces[i] & 7) == 0 || (ei.pieces[i] & 7) > 6 {
                return Err(SyzygyError::CorruptTable(format!(
                    "invalid Syzygy piece code {}",
                    ei.pieces[i]
                )));
            }
        }

        let order = usize::from((header_bytes[0] >> shift) & 0x0f);
        let order2 = if more_pawns {
            usize::from((header_bytes[1] >> shift) & 0x0f)
        } else {
            0x0f
        };

        let mut k = if layout.has_pawns {
            layout.pawns[0]
        } else if layout.kk_enc {
            2
        } else {
            3
        };
        if k == 0 || k > layout.num_pieces {
            return Err(SyzygyError::CorruptTable(
                "invalid leading piece group size".into(),
            ));
        }
        ei.norm[0] = k as u8;

        if more_pawns {
            let p1 = layout.pawns[1];
            if k + p1 > layout.num_pieces {
                return Err(SyzygyError::CorruptTable(
                    "pawn counts exceed total pieces".into(),
                ));
            }
            ei.norm[k] = p1 as u8;
            k += p1;
        }

        let mut i = k;
        while i < layout.num_pieces {
            let mut j = i;
            while j < layout.num_pieces && ei.pieces[j] == ei.pieces[i] {
                ei.norm[i] += 1;
                j += 1;
            }
            i += usize::from(ei.norm[i]);
        }

        let mut n = 64u64 - k as u64;
        let mut f = 1u64;
        let mut step = 0usize;
        let mut iter_guard = 0usize;
        while k < layout.num_pieces || step == order || step == order2 {
            iter_guard += 1;
            if iter_guard > 16 {
                return Err(SyzygyError::CorruptTable(
                    "invalid piece factor ordering".into(),
                ));
            }
            if step == order {
                ei.factor[0] = f;
                let mult = if layout.has_pawns {
                    let p0 = usize::from(ei.norm[0]);
                    if p0 == 0 || p0 > 6 || file_slice >= 4 {
                        return Err(SyzygyError::CorruptTable("invalid pawn slice".into()));
                    }
                    PAWN_FACTOR_FILE[p0 - 1][file_slice]
                } else if layout.kk_enc {
                    462
                } else {
                    31_332
                };
                f = f
                    .checked_mul(mult)
                    .ok_or_else(|| SyzygyError::CorruptTable("tb_size overflow".into()))?;
            } else if step == order2 {
                let p0 = usize::from(ei.norm[0]);
                let p1 = u64::from(ei.norm[p0]);
                ei.factor[p0] = f;
                let mult = subfactor(p1, 48 - p0 as u64);
                f = f
                    .checked_mul(mult)
                    .ok_or_else(|| SyzygyError::CorruptTable("tb_size overflow".into()))?;
            } else {
                let group = u64::from(ei.norm[k]);
                if group == 0 || group > n {
                    return Err(SyzygyError::CorruptTable("invalid piece group size".into()));
                }
                ei.factor[k] = f;
                let mult = subfactor(group, n);
                f = f
                    .checked_mul(mult)
                    .ok_or_else(|| SyzygyError::CorruptTable("tb_size overflow".into()))?;
                n -= group;
                k += group as usize;
            }
            step += 1;
        }

        Ok((ei, f))
    }
}

/// Moves the leading pawn (smallest `FLAP_FILE` value) to `p[0]` and returns its file slice `0..4`.
#[inline]
pub(crate) fn leading_pawn_file(p: &mut [u8; 7], leading_count: usize) -> usize {
    for i in 1..leading_count {
        if FLAP_FILE[usize::from(p[0])] > FLAP_FILE[usize::from(p[i])] {
            p.swap(0, i);
        }
    }
    usize::from(FILE_TO_FILE[usize::from(p[0] & 7)])
}

/// Encodes piece squares `p[0..layout.num_pieces]` into a unique table index (`0..tb_size`).
pub(crate) fn encode_position(
    p: &mut [u8; 7],
    ei: &EncInfo,
    layout: TableLayout,
) -> Result<u64, SyzygyError> {
    let n = layout.num_pieces;

    // Mirror horizontally if the first piece is on files e..h.
    if (p[0] & 0x04) != 0 {
        for sq in p.iter_mut().take(n) {
            *sq ^= 0x07;
        }
    }

    let mut idx: u64;
    let mut k: usize;

    if !layout.has_pawns {
        // Mirror vertically if the first piece is on ranks 5..8.
        if (p[0] & 0x20) != 0 {
            for sq in p.iter_mut().take(n) {
                *sq ^= 0x38;
            }
        }
        // Mirror across a1-h8 diagonal if the first off-diagonal leading piece is above it.
        let diag_limit = if layout.kk_enc { 2 } else { 3 };
        for i in 0..n {
            let od = OFF_DIAG[usize::from(p[i])];
            if od != 0 {
                if od > 0 && i < diag_limit {
                    for sq in p.iter_mut().take(n) {
                        *sq = FLIP_DIAG[usize::from(*sq)];
                    }
                }
                break;
            }
        }

        if layout.kk_enc {
            let kk = KK_IDX[usize::from(TRIANGLE[usize::from(p[0])])][usize::from(p[1])];
            if kk < 0 {
                return Err(SyzygyError::InvalidPosition(
                    "adjacent kings in KK encoding".into(),
                ));
            }
            idx = kk as u64;
            k = 2;
        } else {
            let p0 = usize::from(p[0]);
            let p1 = usize::from(p[1]);
            let p2 = usize::from(p[2]);
            let s1 = usize::from(p1 > p0);
            let s2 = usize::from(p2 > p0) + usize::from(p2 > p1);
            idx = if OFF_DIAG[p0] != 0 {
                (usize::from(TRIANGLE[p0]) * 63 * 62 + (p1 - s1) * 62 + (p2 - s2)) as u64
            } else if OFF_DIAG[p1] != 0 {
                (6 * 63 * 62 + usize::from(DIAG[p0]) * 28 * 62 + usize::from(LOWER[p1]) * 62 + p2
                    - s2) as u64
            } else if OFF_DIAG[p2] != 0 {
                (6 * 63 * 62
                    + 4 * 28 * 62
                    + usize::from(DIAG[p0]) * 7 * 28
                    + (usize::from(DIAG[p1]) - s1) * 28
                    + usize::from(LOWER[p2])) as u64
            } else {
                (6 * 63 * 62
                    + 4 * 28 * 62
                    + 4 * 7 * 28
                    + usize::from(DIAG[p0]) * 7 * 6
                    + (usize::from(DIAG[p1]) - s1) * 6
                    + (usize::from(DIAG[p2]) - s2)) as u64
            };
            k = 3;
        }
        idx *= ei.factor[0];
    } else {
        k = layout.pawns[0];
        // Sort secondary leading-side pawns descending by PAWN_TWIST_FILE.
        for i in 1..k {
            for j in (i + 1)..k {
                if PAWN_TWIST_FILE[usize::from(p[i])] < PAWN_TWIST_FILE[usize::from(p[j])] {
                    p.swap(i, j);
                }
            }
        }
        idx = PAWN_IDX_FILE[k - 1][usize::from(FLAP_FILE[usize::from(p[0])])];
        for i in 1..k {
            idx += BINOMIAL[k - i][usize::from(PAWN_TWIST_FILE[usize::from(p[i])])];
        }
        idx *= ei.factor[0];

        if layout.pawns[1] > 0 {
            let t = k + layout.pawns[1];
            p[k..t].sort_unstable();
            let mut s = 0u64;
            for i in k..t {
                let sq = p[i];
                let mut skips = 0usize;
                for &prev in &p[..k] {
                    skips += usize::from(sq > prev);
                }
                let adj = usize::from(sq)
                    .checked_sub(skips + 8)
                    .ok_or_else(|| SyzygyError::InvalidPosition("invalid pawn rank".into()))?;
                s += BINOMIAL[i - k + 1][adj];
            }
            idx += s * ei.factor[k];
            k = t;
        }
    }

    // Encode remaining piece groups in ascending square order.
    while k < n {
        let group = usize::from(ei.norm[k]);
        let t = k + group;
        p[k..t].sort_unstable();
        let mut s = 0u64;
        for i in k..t {
            let sq = p[i];
            let mut skips = 0usize;
            for &prev in &p[..k] {
                skips += usize::from(sq > prev);
            }
            s += BINOMIAL[i - k + 1][usize::from(sq) - skips];
        }
        idx += s * ei.factor[k];
        k = t;
    }

    Ok(idx)
}
