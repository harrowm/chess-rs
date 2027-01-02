//! Core chess types, position representation, adapter trait, and error types for `syzygy-probe`.

use std::fmt;

/// Side to move or piece color.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Color {
    /// White.
    White = 0,
    /// Black.
    Black = 1,
}

impl Color {
    /// Returns the opposite color.
    #[inline]
    #[must_use]
    pub const fn flip(self) -> Self {
        match self {
            Self::White => Self::Black,
            Self::Black => Self::White,
        }
    }
}

/// Chess piece type (Syzygy numbering: Pawn = 1 .. King = 6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Piece {
    /// Pawn.
    Pawn = 1,
    /// Knight.
    Knight = 2,
    /// Bishop.
    Bishop = 3,
    /// Rook.
    Rook = 4,
    /// Queen.
    Queen = 5,
    /// King.
    King = 6,
}

impl Piece {
    /// Converts a Syzygy piece nibble (`1..=6` for white, `9..=14` for black) into `(Color, Piece)`.
    #[inline]
    #[must_use]
    pub const fn from_syzygy_code(code: u8) -> Option<(Color, Self)> {
        let color = if (code & 8) != 0 {
            Color::Black
        } else {
            Color::White
        };
        let piece = match code & 7 {
            1 => Self::Pawn,
            2 => Self::Knight,
            3 => Self::Bishop,
            4 => Self::Rook,
            5 => Self::Queen,
            6 => Self::King,
            _ => return None,
        };
        Some((color, piece))
    }

    /// Converts a Syzygy piece character (`'P'`, `'N'`, `'B'`, `'R'`, `'Q'`, `'K'`).
    #[inline]
    #[must_use]
    pub const fn from_char(c: u8) -> Option<Self> {
        match c {
            b'P' => Some(Self::Pawn),
            b'N' => Some(Self::Knight),
            b'B' => Some(Self::Bishop),
            b'R' => Some(Self::Rook),
            b'Q' => Some(Self::Queen),
            b'K' => Some(Self::King),
            _ => None,
        }
    }

    /// Returns the uppercase ASCII letter for this piece.
    #[inline]
    #[must_use]
    pub const fn to_char(self) -> char {
        match self {
            Self::Pawn => 'P',
            Self::Knight => 'N',
            Self::Bishop => 'B',
            Self::Rook => 'R',
            Self::Queen => 'Q',
            Self::King => 'K',
        }
    }
}

/// A board square (`0 = a1`, `1 = b1`, ..., `7 = h1`, `8 = a2`, ..., `63 = h8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Square(u8);

impl Square {
    /// Creates a square from a `0..64` index (`a1 = 0`, `h8 = 63`).
    #[inline]
    #[must_use]
    pub const fn new(index: u8) -> Option<Self> {
        if index < 64 { Some(Self(index)) } else { None }
    }

    /// Creates a square from a `0..64` index, masking to 6 bits.
    #[inline]
    #[must_use]
    pub const fn from_masked(index: u8) -> Self {
        Self(index & 63)
    }

    /// Returns the raw `0..64` square index.
    #[inline]
    #[must_use]
    pub const fn index(self) -> u8 {
        self.0
    }

    /// Returns the file (`0 = a .. 7 = h`).
    #[inline]
    #[must_use]
    pub const fn file(self) -> u8 {
        self.0 & 7
    }

    /// Returns the rank (`0 = rank 1 .. 7 = rank 8`).
    #[inline]
    #[must_use]
    pub const fn rank(self) -> u8 {
        self.0 >> 3
    }

    /// Returns a single-bit bitboard for this square.
    #[inline]
    #[must_use]
    pub const fn bit(self) -> u64 {
        1u64 << self.0
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let file = (b'a' + self.file()) as char;
        let rank = (b'1' + self.rank()) as char;
        write!(f, "{file}{rank}")
    }
}

/// A chess move returned by root tablebase probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Move {
    /// Origin square (`0..64`).
    pub from: Square,
    /// Destination square (`0..64`).
    pub to: Square,
    /// Optional promotion piece (`Knight`, `Bishop`, `Rook`, or `Queen`).
    pub promotion: Option<Piece>,
    /// True if this move is an en passant capture.
    pub is_en_passant: bool,
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.from, self.to)?;
        if let Some(p) = self.promotion {
            write!(f, "{}", p.to_char().to_ascii_lowercase())?;
        }
        Ok(())
    }
}

/// Bitboard chess position used for Syzygy tablebase probing.
///
/// Squares follow standard little-endian rank-file mapping (`a1 = 0`, `b1 = 1`, ..., `h8 = 63`).
/// Castling rights must be zero (Syzygy tables do not cover castling positions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Position {
    /// Bitboard of all white pieces.
    pub white: u64,
    /// Bitboard of all black pieces.
    pub black: u64,
    /// Bitboard of all kings.
    pub kings: u64,
    /// Bitboard of all queens.
    pub queens: u64,
    /// Bitboard of all rooks.
    pub rooks: u64,
    /// Bitboard of all bishops.
    pub bishops: u64,
    /// Bitboard of all knights.
    pub knights: u64,
    /// Bitboard of all pawns.
    pub pawns: u64,
    /// Halfmove clock for the 50-move rule (`0..=100`).
    pub rule50: u8,
    /// Optional en passant target square (`Some(sq)` on rank 3 or rank 6, or `None`).
    pub ep: Option<Square>,
    /// Side to move.
    pub turn: Color,
}

impl Position {
    /// Bitboard of all occupied squares.
    #[inline]
    #[must_use]
    pub const fn occupied(&self) -> u64 {
        self.white | self.black
    }

    /// Total number of pieces on the board.
    #[inline]
    #[must_use]
    pub const fn piece_count(&self) -> u32 {
        self.occupied().count_ones()
    }

    /// Bitboard of pieces belonging to `color`.
    #[inline]
    #[must_use]
    pub const fn by_color(&self, color: Color) -> u64 {
        match color {
            Color::White => self.white,
            Color::Black => self.black,
        }
    }

    /// Bitboard of pieces of type `piece` (both colors).
    #[inline]
    #[must_use]
    pub const fn by_piece(&self, piece: Piece) -> u64 {
        match piece {
            Piece::Pawn => self.pawns,
            Piece::Knight => self.knights,
            Piece::Bishop => self.bishops,
            Piece::Rook => self.rooks,
            Piece::Queen => self.queens,
            Piece::King => self.kings,
        }
    }

    /// Bitboard of pieces of `(color, piece)`.
    #[inline]
    #[must_use]
    pub const fn pieces(&self, color: Color, piece: Piece) -> u64 {
        self.by_color(color) & self.by_piece(piece)
    }

    /// Canonical material counts `[white_p, white_n, white_b, white_r, white_q, white_k, black_p, ...]`.
    #[inline]
    #[must_use]
    pub const fn material_key(&self) -> MaterialKey {
        MaterialKey {
            counts: [
                self.pieces(Color::White, Piece::Pawn).count_ones() as u8,
                self.pieces(Color::White, Piece::Knight).count_ones() as u8,
                self.pieces(Color::White, Piece::Bishop).count_ones() as u8,
                self.pieces(Color::White, Piece::Rook).count_ones() as u8,
                self.pieces(Color::White, Piece::Queen).count_ones() as u8,
                self.pieces(Color::White, Piece::King).count_ones() as u8,
                self.pieces(Color::Black, Piece::Pawn).count_ones() as u8,
                self.pieces(Color::Black, Piece::Knight).count_ones() as u8,
                self.pieces(Color::Black, Piece::Bishop).count_ones() as u8,
                self.pieces(Color::Black, Piece::Rook).count_ones() as u8,
                self.pieces(Color::Black, Piece::Queen).count_ones() as u8,
                self.pieces(Color::Black, Piece::King).count_ones() as u8,
            ],
        }
    }

    /// Parses a standard FEN string into a [`Position`].
    ///
    /// Returns [`SyzygyError::InvalidPosition`] if the FEN is malformed or includes castling rights.
    pub fn from_fen(fen: &str) -> Result<Self, SyzygyError> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err(SyzygyError::InvalidPosition(
                "FEN requires at least 4 fields".into(),
            ));
        }
        let mut white = 0u64;
        let mut black = 0u64;
        let mut kings = 0u64;
        let mut queens = 0u64;
        let mut rooks = 0u64;
        let mut bishops = 0u64;
        let mut knights = 0u64;
        let mut pawns = 0u64;

        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err(SyzygyError::InvalidPosition("FEN must have 8 ranks".into()));
        }
        for (r_idx, rank_str) in ranks.iter().enumerate() {
            let rank = 7 - r_idx;
            let mut file = 0usize;
            for b in rank_str.bytes() {
                if (b'1'..=b'8').contains(&b) {
                    file += (b - b'0') as usize;
                } else {
                    if file >= 8 {
                        return Err(SyzygyError::InvalidPosition("FEN rank overflow".into()));
                    }
                    let bit = 1u64 << (rank * 8 + file);
                    if b.is_ascii_uppercase() {
                        white |= bit;
                    } else {
                        black |= bit;
                    }
                    match b.to_ascii_lowercase() {
                        b'p' => pawns |= bit,
                        b'n' => knights |= bit,
                        b'b' => bishops |= bit,
                        b'r' => rooks |= bit,
                        b'q' => queens |= bit,
                        b'k' => kings |= bit,
                        _ => {
                            return Err(SyzygyError::InvalidPosition(format!(
                                "invalid FEN piece '{}'",
                                b as char
                            )));
                        }
                    }
                    file += 1;
                }
            }
            if file != 8 {
                return Err(SyzygyError::InvalidPosition(
                    "FEN rank does not span 8 files".into(),
                ));
            }
        }

        let turn = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err(SyzygyError::InvalidPosition("invalid side to move".into())),
        };

        if parts[2] != "-" {
            return Err(SyzygyError::CastlingNotSupported);
        }

        let ep = if parts[3] == "-" {
            None
        } else {
            let eb = parts[3].as_bytes();
            if eb.len() != 2 || !(b'a'..=b'h').contains(&eb[0]) || !(b'1'..=b'8').contains(&eb[1]) {
                return Err(SyzygyError::InvalidPosition(
                    "invalid en passant square".into(),
                ));
            }
            Square::new((eb[1] - b'1') * 8 + (eb[0] - b'a'))
        };

        let rule50 = if parts.len() >= 5 {
            parts[4]
                .parse::<u8>()
                .map_err(|_| SyzygyError::InvalidPosition("invalid halfmove clock".into()))?
        } else {
            0
        };

        let pos = Self {
            white,
            black,
            kings,
            queens,
            rooks,
            bishops,
            knights,
            pawns,
            rule50,
            ep,
            turn,
        };
        pos.validate()?;
        Ok(pos)
    }

    /// Validates basic structural invariants (exactly 1 king per side, no pawns on rank 1/8, disjoint bitboards).
    pub fn validate(&self) -> Result<(), SyzygyError> {
        if (self.white & self.black) != 0 {
            return Err(SyzygyError::InvalidPosition(
                "white and black bitboards overlap".into(),
            ));
        }
        let pieces_union =
            self.kings | self.queens | self.rooks | self.bishops | self.knights | self.pawns;
        if pieces_union != (self.white | self.black) {
            return Err(SyzygyError::InvalidPosition(
                "color and piece bitboards mismatch".into(),
            ));
        }
        let sum_counts = self.kings.count_ones()
            + self.queens.count_ones()
            + self.rooks.count_ones()
            + self.bishops.count_ones()
            + self.knights.count_ones()
            + self.pawns.count_ones();
        if sum_counts != pieces_union.count_ones() {
            return Err(SyzygyError::InvalidPosition(
                "piece type bitboards overlap".into(),
            ));
        }
        if self.pieces(Color::White, Piece::King).count_ones() != 1
            || self.pieces(Color::Black, Piece::King).count_ones() != 1
        {
            return Err(SyzygyError::InvalidPosition(
                "each side must have exactly one king".into(),
            ));
        }
        const RANK_1_8: u64 = 0xFF00_0000_0000_00FF;
        if (self.pawns & RANK_1_8) != 0 {
            return Err(SyzygyError::InvalidPosition("pawn on rank 1 or 8".into()));
        }
        Ok(())
    }
}

/// Exact material signature of a position (`[WP, WN, WB, WR, WQ, WK, BP, BN, BB, BR, BQ, BK]`).
///
/// Using an exact byte array instead of a 64-bit hash eliminates any possibility of hash collisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaterialKey {
    /// Counts per `(color, piece)` slot.
    pub counts: [u8; 12],
}

impl MaterialKey {
    /// Returns the color-flipped material signature (White and Black counts swapped).
    #[inline]
    #[must_use]
    pub const fn flipped(self) -> Self {
        Self {
            counts: [
                self.counts[6],
                self.counts[7],
                self.counts[8],
                self.counts[9],
                self.counts[10],
                self.counts[11],
                self.counts[0],
                self.counts[1],
                self.counts[2],
                self.counts[3],
                self.counts[4],
                self.counts[5],
            ],
        }
    }

    /// True if White and Black have identical material.
    #[inline]
    #[must_use]
    pub const fn is_symmetric(self) -> bool {
        self.counts[0] == self.counts[6]
            && self.counts[1] == self.counts[7]
            && self.counts[2] == self.counts[8]
            && self.counts[3] == self.counts[9]
            && self.counts[4] == self.counts[10]
            && self.counts[5] == self.counts[11]
    }

    /// True if either side has at least one pawn.
    #[inline]
    #[must_use]
    pub const fn has_pawns(self) -> bool {
        self.counts[0] > 0 || self.counts[6] > 0
    }

    /// Total piece count across both sides.
    #[inline]
    #[must_use]
    pub const fn piece_count(self) -> u8 {
        self.counts[0]
            + self.counts[1]
            + self.counts[2]
            + self.counts[3]
            + self.counts[4]
            + self.counts[5]
            + self.counts[6]
            + self.counts[7]
            + self.counts[8]
            + self.counts[9]
            + self.counts[10]
            + self.counts[11]
    }

    /// True if this is a bare-kings-only `KvK` position.
    #[inline]
    #[must_use]
    pub const fn is_kvk(self) -> bool {
        self.piece_count() == 2 && self.counts[5] == 1 && self.counts[11] == 1
    }

    /// Parses a Syzygy table stem such as `"KQvKR"` or `"KPPvKP"` into a [`MaterialKey`].
    #[must_use]
    pub fn from_table_name(name: &str) -> Option<Self> {
        let (w_part, b_part) = name.split_once('v')?;
        if w_part.is_empty() || b_part.is_empty() || b_part.contains('v') {
            return None;
        }
        let mut counts = [0u8; 12];
        for b in w_part.bytes() {
            let p = Piece::from_char(b)?;
            counts[(p as usize) - 1] += 1;
        }
        for b in b_part.bytes() {
            let p = Piece::from_char(b)?;
            counts[6 + (p as usize) - 1] += 1;
        }
        if counts[5] != 1 || counts[11] != 1 {
            return None;
        }
        let total: u8 = counts.iter().sum();
        if !(3..=7).contains(&total) {
            return None;
        }
        Some(Self { counts })
    }
}

/// Win/Draw/Loss outcome from the side-to-move's perspective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(i8)]
pub enum Wdl {
    /// Unconditional loss within the 50-move rule (`-2`).
    Loss = -2,
    /// Loss that is saved by the 50-move rule (`-1`).
    BlessedLoss = -1,
    /// Exact draw (`0`).
    Draw = 0,
    /// Win that is frustrated by the 50-move rule (`+1`).
    CursedWin = 1,
    /// Unconditional win within the 50-move rule (`+2`).
    Win = 2,
}

impl Wdl {
    /// Converts a raw Syzygy WDL byte (`0..=4`) or signed value (`-2..=2`) into [`Wdl`].
    #[inline]
    #[must_use]
    pub const fn from_i32(v: i32) -> Option<Self> {
        match v {
            -2 => Some(Self::Loss),
            -1 => Some(Self::BlessedLoss),
            0 => Some(Self::Draw),
            1 => Some(Self::CursedWin),
            2 => Some(Self::Win),
            _ => None,
        }
    }

    /// Negates the WDL outcome (opponent's perspective).
    #[inline]
    #[must_use]
    pub const fn neg(self) -> Self {
        match self {
            Self::Loss => Self::Win,
            Self::BlessedLoss => Self::CursedWin,
            Self::Draw => Self::Draw,
            Self::CursedWin => Self::BlessedLoss,
            Self::Win => Self::Loss,
        }
    }

    /// Returns the signed integer value in `-2..=2`.
    #[inline]
    #[must_use]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Ranked root move returned by [`crate::SyzygyTables::probe_root_dtz`] or `probe_root_wdl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootMove {
    /// The legal chess move.
    pub mv: Move,
    /// WDL outcome of the position *after* playing `mv` (from the root side-to-move's perspective,
    /// adjusted for `rule50` when probing DTZ).
    pub wdl: Wdl,
    /// Signed DTZ in plies from the root side-to-move's perspective (`> 0` win, `0` draw, `< 0` loss).
    pub dtz: i32,
    /// Ordering rank (higher is better; matches standard Stockfish/Fathom DTZ ranking).
    pub tb_rank: i32,
}

/// Complete result of a root DTZ probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootProbeResult {
    /// Root position's WDL outcome (adjusted for the current `rule50` halfmove clock).
    pub wdl: Wdl,
    /// Root position's signed DTZ in plies (`> 0` win, `0` draw, `< 0` loss).
    pub dtz: i32,
    /// Optimal move to play at the root (or `None` if checkmate/stalemate).
    pub best_move: Option<Move>,
    /// All legal root moves sorted from best to worst.
    pub moves: Vec<RootMove>,
}

/// How tablebase files are backed during probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StorageMode {
    /// Automatically loads tables up to 16 MiB into memory (`Memory`) and streams larger 6–7 piece
    /// tables on demand (`Disk`). Best balance of speed and RAM.
    #[default]
    Auto,
    /// Keep only headers and sparse block indices in RAM; read individual compressed blocks on demand
    /// using safe positioned file I/O (`FileExt::read_at` / `seek_read`). Recommended for 6–7 piece tables.
    Disk,
    /// Load entire `.rtbw` / `.rtbz` files into memory (`Arc<[u8]>`) on first use. Fastest for 3–5 piece tables.
    Memory,
}

/// Errors returned by Syzygy tablebase loading and probing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyzygyError {
    /// An I/O error occurred while reading a directory or tablebase file.
    Io(String),
    /// The required tablebase file is not loaded or does not cover this material configuration.
    TableNotFound,
    /// The position has more pieces than the loaded tables support (or more than 7 pieces).
    TooManyPieces,
    /// Castling rights are not supported by Syzygy tablebases.
    CastlingNotSupported,
    /// The input position is structurally invalid.
    InvalidPosition(String),
    /// A `.rtbw` or `.rtbz` file is truncated, has a bad magic number, or contains invalid data.
    CorruptTable(String),
}

impl fmt::Display for SyzygyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "syzygy I/O error: {msg}"),
            Self::TableNotFound => write!(f, "syzygy tablebase not found for material"),
            Self::TooManyPieces => write!(f, "position has more pieces than loaded tables"),
            Self::CastlingNotSupported => write!(f, "syzygy does not support castling rights"),
            Self::InvalidPosition(msg) => write!(f, "invalid chess position: {msg}"),
            Self::CorruptTable(msg) => write!(f, "corrupt syzygy tablebase: {msg}"),
        }
    }
}

impl std::error::Error for SyzygyError {}

impl From<std::io::Error> for SyzygyError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

/// Adapter trait allowing chess engines to plug in their own attack tables (optional).
///
/// Standalone callers can simply use [`BuiltInAdapter`] (the default type parameter on
/// [`crate::SyzygyTables`]).
pub trait BoardAdapter {
    /// Bitboard of squares attacked by a pawn of `color` on `sq`.
    fn pawn_attacks(color: Color, sq: Square) -> u64;
    /// Bitboard of squares attacked by a knight on `sq`.
    fn knight_attacks(sq: Square) -> u64;
    /// Bitboard of squares attacked by a bishop on `sq` given board occupancy `occ`.
    fn bishop_attacks(sq: Square, occ: u64) -> u64;
    /// Bitboard of squares attacked by a rook on `sq` given board occupancy `occ`.
    fn rook_attacks(sq: Square, occ: u64) -> u64;
    /// Bitboard of squares attacked by a queen on `sq` given board occupancy `occ`.
    #[inline]
    fn queen_attacks(sq: Square, occ: u64) -> u64 {
        Self::bishop_attacks(sq, occ) | Self::rook_attacks(sq, occ)
    }
    /// Bitboard of squares attacked by a king on `sq`.
    fn king_attacks(sq: Square) -> u64;
}

/// Zero-dependency built-in safe-Rust attack generator implementing [`BoardAdapter`].
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltInAdapter;

const NOT_A_FILE: u64 = 0xFEFE_FEFE_FEFE_FEFE;
const NOT_H_FILE: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const NOT_AB_FILE: u64 = 0xFCFC_FCFC_FCFC_FCFC;
const NOT_GH_FILE: u64 = 0x3F3F_3F3F_3F3F_3F3F;

const fn make_knight_attacks() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let b = 1u64 << sq;
        let mut att = 0u64;
        att |= (b & NOT_H_FILE) << 17;
        att |= (b & NOT_A_FILE) << 15;
        att |= (b & NOT_GH_FILE) << 10;
        att |= (b & NOT_AB_FILE) << 6;
        att |= (b & NOT_A_FILE) >> 17;
        att |= (b & NOT_H_FILE) >> 15;
        att |= (b & NOT_AB_FILE) >> 10;
        att |= (b & NOT_GH_FILE) >> 6;
        table[sq] = att;
        sq += 1;
    }
    table
}

const fn make_king_attacks() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let b = 1u64 << sq;
        let mut att = 0u64;
        att |= b << 8;
        att |= b >> 8;
        att |= (b & NOT_H_FILE) << 1;
        att |= (b & NOT_A_FILE) >> 1;
        att |= (b & NOT_H_FILE) << 9;
        att |= (b & NOT_A_FILE) << 7;
        att |= (b & NOT_H_FILE) >> 7;
        att |= (b & NOT_A_FILE) >> 9;
        table[sq] = att;
        sq += 1;
    }
    table
}

const KNIGHT_TABLE: [u64; 64] = make_knight_attacks();
const KING_TABLE: [u64; 64] = make_king_attacks();

#[inline]
const fn ray_attacks(sq: u8, occ: u64, df: i8, dr: i8) -> u64 {
    let mut att = 0u64;
    let mut f = (sq & 7) as i8 + df;
    let mut r = (sq >> 3) as i8 + dr;
    while f >= 0 && f < 8 && r >= 0 && r < 8 {
        let bit = 1u64 << ((r as u8) * 8 + (f as u8));
        att |= bit;
        if (occ & bit) != 0 {
            break;
        }
        f += df;
        r += dr;
    }
    att
}

impl BoardAdapter for BuiltInAdapter {
    #[inline]
    fn pawn_attacks(color: Color, sq: Square) -> u64 {
        let b = sq.bit();
        match color {
            Color::White => ((b & NOT_A_FILE) << 7) | ((b & NOT_H_FILE) << 9),
            Color::Black => ((b & NOT_H_FILE) >> 7) | ((b & NOT_A_FILE) >> 9),
        }
    }

    #[inline]
    fn knight_attacks(sq: Square) -> u64 {
        KNIGHT_TABLE[sq.index() as usize]
    }

    #[inline]
    fn bishop_attacks(sq: Square, occ: u64) -> u64 {
        let s = sq.index();
        ray_attacks(s, occ, 1, 1)
            | ray_attacks(s, occ, -1, 1)
            | ray_attacks(s, occ, 1, -1)
            | ray_attacks(s, occ, -1, -1)
    }

    #[inline]
    fn rook_attacks(sq: Square, occ: u64) -> u64 {
        let s = sq.index();
        ray_attacks(s, occ, 1, 0)
            | ray_attacks(s, occ, -1, 0)
            | ray_attacks(s, occ, 0, 1)
            | ray_attacks(s, occ, 0, -1)
    }

    #[inline]
    fn king_attacks(sq: Square) -> u64 {
        KING_TABLE[sq.index() as usize]
    }
}
