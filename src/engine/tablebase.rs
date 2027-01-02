//! Endgame tablebase WDL/DTZ probing (`Tablebase`) powered by our zero-`unsafe`, zero-dependency,
//! MIT/Apache-2.0 clean-room `syzygy-probe` crate (3–7 piece Syzygy `.rtbw` / `.rtbz` files via
//! UCI `SyzygyPath`) plus a zero-dependency exact WDL oracle for elementary 2- and 3-piece
//! endgames (`KvK`, `KNvK`, `KBvK`, `KQvK`, `KRvK`).

use std::path::{Path, PathBuf};

use syzygy_probe::{
    BoardAdapter, Color as SyzygyColor, Piece as SyzygyPiece, Position as SyzygyPosition,
    Square as SyzygySquare, StorageMode, SyzygyTables, Wdl as SyzygyWdl,
};

use crate::board::Position;
use crate::board::attacks;
use crate::board::bitboard::Bitboard;
use crate::board::moves::{Move, MoveList};
use crate::board::types::{Color, Piece, Square};

/// Decisive Syzygy tablebase win score (below `MATE_BOUND = 28_000`, above any NNUE eval).
pub const TB_WIN_SCORE: i32 = 20_000;

/// Standard Syzygy Win/Draw/Loss probe outcome from the side-to-move's perspective.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wdl {
    Win,
    CursedWin,
    Draw,
    BlessedLoss,
    Loss,
}

impl Wdl {
    /// Converts a WDL probe outcome to a decisive search score (or `0` for draw/cursed/blessed).
    #[inline]
    #[must_use]
    pub const fn to_score(self, ply: usize) -> i32 {
        match self {
            Self::Win => TB_WIN_SCORE - ply as i32,
            Self::Loss => -TB_WIN_SCORE + ply as i32,
            Self::CursedWin | Self::Draw | Self::BlessedLoss => 0,
        }
    }

    #[inline]
    const fn from_syzygy(res: SyzygyWdl) -> Self {
        match res {
            SyzygyWdl::Win => Self::Win,
            SyzygyWdl::CursedWin => Self::CursedWin,
            SyzygyWdl::Draw => Self::Draw,
            SyzygyWdl::BlessedLoss => Self::BlessedLoss,
            SyzygyWdl::Loss => Self::Loss,
        }
    }
}

/// Pure-safe-Rust `syzygy_probe::BoardAdapter` bridging `chess-rs` bitboard attack tables.
#[derive(Debug, Clone, Copy)]
pub struct ChessRsAdapter;

impl BoardAdapter for ChessRsAdapter {
    #[inline]
    fn pawn_attacks(color: SyzygyColor, sq: SyzygySquare) -> u64 {
        let Some(s) = Square::from_u8(sq.index()) else {
            return 0;
        };
        let c = match color {
            SyzygyColor::White => Color::White,
            SyzygyColor::Black => Color::Black,
        };
        attacks::pawn_attacks(c, s).0
    }

    #[inline]
    fn knight_attacks(sq: SyzygySquare) -> u64 {
        Square::from_u8(sq.index()).map_or(0, |s| attacks::knight_attacks(s).0)
    }

    #[inline]
    fn bishop_attacks(sq: SyzygySquare, occupied: u64) -> u64 {
        Square::from_u8(sq.index()).map_or(0, |s| attacks::bishop_attacks(s, Bitboard(occupied)).0)
    }

    #[inline]
    fn rook_attacks(sq: SyzygySquare, occupied: u64) -> u64 {
        Square::from_u8(sq.index()).map_or(0, |s| attacks::rook_attacks(s, Bitboard(occupied)).0)
    }

    #[inline]
    fn queen_attacks(sq: SyzygySquare, occupied: u64) -> u64 {
        Square::from_u8(sq.index()).map_or(0, |s| attacks::queen_attacks(s, Bitboard(occupied)).0)
    }

    #[inline]
    fn king_attacks(sq: SyzygySquare) -> u64 {
        Square::from_u8(sq.index()).map_or(0, |s| attacks::king_attacks(s).0)
    }
}

/// Abstract endgame tablebase probe interface.
pub trait Tablebase: Send + Sync {
    /// Maximum number of pieces supported by this tablebase.
    fn max_pieces(&self) -> u32;

    /// Probes the exact WDL outcome for `pos` (only called when `castling` is empty and piece
    /// count `<= max_pieces()`).
    fn probe_wdl(&self, pos: &Position) -> Option<Wdl>;
}

/// Syzygy 3–7 piece WDL/DTZ tablebase engine backed by our zero-`unsafe` `syzygy-probe` crate,
/// plus a built-in 2/3-piece elementary WDL fallback when no `.rtbw` files are loaded.
#[derive(Default)]
pub struct EndgameTablebase {
    syzygy_path: Option<PathBuf>,
    syzygy: Option<SyzygyTables<ChessRsAdapter>>,
    syzygy_max_pieces: u32,
}

impl std::fmt::Debug for EndgameTablebase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EndgameTablebase")
            .field("syzygy_path", &self.syzygy_path)
            .field("syzygy_loaded", &self.syzygy.is_some())
            .field("syzygy_max_pieces", &self.syzygy_max_pieces)
            .finish()
    }
}

impl EndgameTablebase {
    /// Creates a tablebase oracle with no external Syzygy directory configured.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures an external Syzygy directory path if it exists on disk, loading `.rtbw`/`.rtbz`
    /// tables via `syzygy-probe` when present.
    pub fn set_syzygy_path(&mut self, path: &Path) -> bool {
        self.syzygy = None;
        self.syzygy_max_pieces = 0;

        let path_str = path.to_string_lossy();
        if path_str.is_empty() || path_str == "<empty>" {
            self.syzygy_path = None;
            return false;
        }
        let sep = if cfg!(windows) { ';' } else { ':' };
        let any_dir = path_str
            .split(sep)
            .filter(|s| !s.is_empty())
            .any(|s| Path::new(s).is_dir());
        if !any_dir {
            self.syzygy_path = None;
            return false;
        }
        self.syzygy_path = Some(path.to_path_buf());
        let mut tb = SyzygyTables::<ChessRsAdapter>::with_adapter();
        if tb.add_paths(&path_str, StorageMode::Auto).is_ok() && tb.max_pieces() >= 3 {
            self.syzygy_max_pieces = tb.max_pieces();
            self.syzygy = Some(tb);
        }
        true
    }

    /// True if external Syzygy `.rtbw` tablebases are currently loaded.
    #[inline]
    #[must_use]
    pub fn has_syzygy(&self) -> bool {
        self.syzygy.is_some()
    }

    /// Maximum piece count covered by loaded Syzygy `.rtbw` files (`0` if none loaded).
    #[inline]
    #[must_use]
    pub const fn syzygy_max_pieces(&self) -> u32 {
        self.syzygy_max_pieces
    }

    /// Configured Syzygy directory, if any.
    #[must_use]
    pub fn syzygy_path(&self) -> Option<&Path> {
        self.syzygy_path.as_deref()
    }

    /// Converts a `chess-rs` [`Position`] into a [`SyzygyPosition`].
    #[inline]
    fn to_syzygy_pos(pos: &Position) -> SyzygyPosition {
        SyzygyPosition {
            white: pos.color_bb(Color::White).0,
            black: pos.color_bb(Color::Black).0,
            kings: pos.kind_bb(Piece::King).0,
            queens: pos.kind_bb(Piece::Queen).0,
            rooks: pos.kind_bb(Piece::Rook).0,
            bishops: pos.kind_bb(Piece::Bishop).0,
            knights: pos.kind_bb(Piece::Knight).0,
            pawns: pos.kind_bb(Piece::Pawn).0,
            rule50: u8::try_from(pos.halfmove_clock()).unwrap_or(u8::MAX),
            ep: pos
                .ep_square()
                .and_then(|sq| u8::try_from(sq.index()).ok().and_then(SyzygySquare::new)),
            turn: match pos.side_to_move() {
                Color::White => SyzygyColor::White,
                Color::Black => SyzygyColor::Black,
            },
        }
    }

    /// Probes Syzygy WDL tables only (lock-free & thread-safe for in-search Lazy SMP probes).
    #[inline]
    #[must_use]
    pub fn probe_syzygy_wdl(&self, pos: &Position) -> Option<Wdl> {
        let tb = self.syzygy.as_ref()?;
        let count = pos.occupied().count();
        if count > self.syzygy_max_pieces
            || pos.castling_rights().bits() != 0
            || pos.halfmove_clock() != 0
        {
            return None;
        }
        let sp = Self::to_syzygy_pos(pos);
        tb.probe_wdl(&sp).ok().map(Wdl::from_syzygy)
    }

    /// Probes Syzygy DTZ tables at the root and returns `(best_legal_move, wdl, dtz_plies)`.
    #[must_use]
    pub fn probe_root_dtz(&self, pos: &Position) -> Option<(Move, Wdl, u16)> {
        let tb = self.syzygy.as_ref()?;
        let count = pos.occupied().count();
        if count > self.syzygy_max_pieces || pos.castling_rights().bits() != 0 {
            return None;
        }
        let sp = Self::to_syzygy_pos(pos);
        let root = tb.probe_root_dtz(&sp).ok()?;
        let best = root.best_move?;
        let from_sq = Square::from_u8(best.from.index())?;
        let to_sq = Square::from_u8(best.to.index())?;
        let promo = best.promotion.and_then(syzygy_promo);
        let mut legal = MoveList::new();
        pos.generate_legal(&mut legal);
        let matched = legal
            .as_slice()
            .iter()
            .copied()
            .find(|&mv| mv.from() == from_sq && mv.to() == to_sq && mv.promotion() == promo)?;
        let dtz_abs = u16::try_from(root.dtz.unsigned_abs()).unwrap_or(u16::MAX);
        Some((matched, Wdl::from_syzygy(root.wdl), dtz_abs))
    }
}

/// Maps `syzygy-probe` promotion piece enums to `chess-rs` `Option<Piece>`.
#[inline]
const fn syzygy_promo(p: SyzygyPiece) -> Option<Piece> {
    match p {
        SyzygyPiece::Queen => Some(Piece::Queen),
        SyzygyPiece::Rook => Some(Piece::Rook),
        SyzygyPiece::Bishop => Some(Piece::Bishop),
        SyzygyPiece::Knight => Some(Piece::Knight),
        SyzygyPiece::Pawn | SyzygyPiece::King => None,
    }
}

impl Tablebase for EndgameTablebase {
    fn max_pieces(&self) -> u32 {
        self.syzygy_max_pieces.max(3)
    }

    fn probe_wdl(&self, pos: &Position) -> Option<Wdl> {
        if let Some(wdl) = self.probe_syzygy_wdl(pos) {
            return Some(wdl);
        }

        let count = pos.occupied().count();
        if count > 3 || pos.castling_rights().bits() != 0 {
            return None;
        }
        if pos.is_insufficient_material() {
            return Some(Wdl::Draw);
        }

        // Exact 3-piece K+Q vs K and K+R vs K evaluation (assuming the heavy piece cannot be
        // immediately captured by the enemy king on the turn to move).
        let us = pos.side_to_move();
        let them = us.flip();
        let our_heavy = pos.piece_bb(us, Piece::Queen) | pos.piece_bb(us, Piece::Rook);
        let their_heavy = pos.piece_bb(them, Piece::Queen) | pos.piece_bb(them, Piece::Rook);

        if our_heavy.is_non_empty() && their_heavy.is_empty() {
            return Some(Wdl::Win);
        }
        if their_heavy.is_non_empty() && our_heavy.is_empty() {
            let piece_sq = their_heavy.lsb()?;
            // If we can capture the lone heavy piece safely with our king, it's a draw!
            let ksq = pos.king_square(us);
            let can_capture = attacks::king_attacks(ksq).contains(piece_sq)
                && !attacks::king_attacks(pos.king_square(them)).contains(piece_sq);
            return Some(if can_capture { Wdl::Draw } else { Wdl::Loss });
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elementary_endgame_wdl_probes() {
        let mut tb = EndgameTablebase::new();
        assert_eq!(tb.max_pieces(), 3);
        assert!(!tb.has_syzygy());
        assert_eq!(tb.syzygy_max_pieces(), 0);
        assert_eq!(tb.syzygy_path(), None);
        assert!(format!("{tb:?}").contains("EndgameTablebase"));
        assert!(!tb.set_syzygy_path(Path::new("")));
        assert!(!tb.set_syzygy_path(Path::new("<empty>")));
        assert!(!tb.set_syzygy_path(Path::new("/nonexistent/syzygy")));
        let tmp = std::env::temp_dir();
        assert!(tb.set_syzygy_path(&tmp));
        assert_eq!(tb.syzygy_path(), Some(tmp.as_path()));
        assert!(!tb.has_syzygy());

        // Exercise ChessRsAdapter attack bridges directly.
        let sq12 = SyzygySquare::new(12).unwrap();
        let sq52 = SyzygySquare::new(52).unwrap();
        let sq27 = SyzygySquare::new(27).unwrap();
        assert_ne!(ChessRsAdapter::pawn_attacks(SyzygyColor::White, sq12), 0);
        assert_ne!(ChessRsAdapter::pawn_attacks(SyzygyColor::Black, sq52), 0);
        assert_ne!(
            ChessRsAdapter::knight_attacks(SyzygySquare::new(1).unwrap()),
            0
        );
        assert_ne!(ChessRsAdapter::bishop_attacks(sq27, 0), 0);
        assert_ne!(
            ChessRsAdapter::rook_attacks(SyzygySquare::new(0).unwrap(), 0),
            0
        );
        assert_ne!(ChessRsAdapter::queen_attacks(sq27, 0), 0);
        assert_ne!(
            ChessRsAdapter::king_attacks(SyzygySquare::new(4).unwrap()),
            0
        );
        assert_eq!(Wdl::from_syzygy(SyzygyWdl::Win), Wdl::Win);
        assert_eq!(Wdl::from_syzygy(SyzygyWdl::CursedWin), Wdl::CursedWin);
        assert_eq!(Wdl::from_syzygy(SyzygyWdl::Draw), Wdl::Draw);
        assert_eq!(Wdl::from_syzygy(SyzygyWdl::BlessedLoss), Wdl::BlessedLoss);
        assert_eq!(Wdl::from_syzygy(SyzygyWdl::Loss), Wdl::Loss);
        assert_eq!(syzygy_promo(SyzygyPiece::Queen), Some(Piece::Queen));
        assert_eq!(syzygy_promo(SyzygyPiece::Rook), Some(Piece::Rook));
        assert_eq!(syzygy_promo(SyzygyPiece::Bishop), Some(Piece::Bishop));
        assert_eq!(syzygy_promo(SyzygyPiece::Knight), Some(Piece::Knight));
        assert_eq!(syzygy_promo(SyzygyPiece::Pawn), None);
        assert_eq!(syzygy_promo(SyzygyPiece::King), None);

        let kvk = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(tb.probe_wdl(&kvk), Some(Wdl::Draw));
        assert_eq!(tb.probe_root_dtz(&kvk), None);

        let kqvk_w = Position::from_fen("4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1").unwrap();
        assert_eq!(tb.probe_wdl(&kqvk_w), Some(Wdl::Win));
        assert!(Wdl::Win.to_score(2) > 19_000);
        assert!(Wdl::Loss.to_score(2) < -19_000);
        assert_eq!(Wdl::Draw.to_score(0), 0);

        // Undefended rook next to opponent king -> opponent captures for draw.
        let hanging_r = Position::from_fen("4k3/3R4/8/8/8/8/8/4K3 b - - 0 1").unwrap();
        assert_eq!(tb.probe_wdl(&hanging_r), Some(Wdl::Draw));

        // Safe rook away from opponent king -> losing for lone king.
        let safe_r = Position::from_fen("4k3/8/8/8/8/8/3R4/4K3 b - - 0 1").unwrap();
        assert_eq!(tb.probe_wdl(&safe_r), Some(Wdl::Loss));

        // Startpos has >3 pieces -> None.
        assert_eq!(tb.probe_wdl(&Position::startpos()), None);

        // Exercise to_syzygy_pos + real WDL/DTZ probing via self-contained synthetic KBvK tables
        // (runs on every CI runner without needing external Syzygy downloads).
        let sp_w = EndgameTablebase::to_syzygy_pos(&kqvk_w);
        assert_eq!(sp_w.turn, SyzygyColor::White);
        let sp_b = EndgameTablebase::to_syzygy_pos(&hanging_r);
        assert_eq!(sp_b.turn, SyzygyColor::Black);

        let syn_dir = std::env::temp_dir().join(format!("chess_rs_tb_unit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&syn_dir);
        std::fs::create_dir_all(&syn_dir).unwrap();
        let mut wdl_bytes = Vec::new();
        wdl_bytes.extend_from_slice(&0x5d23_e871u32.to_le_bytes()); // WDL magic
        wdl_bytes.push(0x01); // split = true
        wdl_bytes.extend_from_slice(&[0x00, 0x66, 0xee, 0x33, 0x00]); // EncInfo: WK, BK, WB + pad
        wdl_bytes.extend_from_slice(&[0x80, 2, 0x80, 2]); // constant Draw (2) for WTM & BTM
        wdl_bytes.resize(80, 0); // len % 64 == 16
        let mut dtz_bytes = Vec::new();
        dtz_bytes.extend_from_slice(&0xa50c_66d7u32.to_le_bytes()); // DTZ magic
        dtz_bytes.push(0x00);
        dtz_bytes.extend_from_slice(&[0x00, 0x06, 0x0e, 0x03, 0x00]); // EncInfo + pad
        dtz_bytes.extend_from_slice(&[0x80, 0x00]); // constant DTZ = 0
        dtz_bytes.resize(80, 0); // len % 64 == 16
        std::fs::write(syn_dir.join("KBvK.rtbw"), &wdl_bytes).unwrap();
        std::fs::write(syn_dir.join("KBvK.rtbz"), &dtz_bytes).unwrap();

        assert!(tb.set_syzygy_path(&syn_dir));
        assert!(tb.has_syzygy());
        assert_eq!(tb.syzygy_max_pieces(), 3);
        let kbvk = Position::from_fen("4k3/8/8/8/8/4B3/8/4K3 w - - 0 1").unwrap();
        assert_eq!(tb.probe_syzygy_wdl(&kbvk), Some(Wdl::Draw));
        let (mv, wdl, dtz) = tb.probe_root_dtz(&kbvk).unwrap();
        assert_eq!(wdl, Wdl::Draw);
        assert_eq!(dtz, 0);
        assert_ne!(mv.from(), mv.to());
        assert_eq!(tb.probe_syzygy_wdl(&Position::startpos()), None);
        assert_eq!(tb.probe_root_dtz(&Position::startpos()), None);
        let _ = std::fs::remove_dir_all(&syn_dir);
    }
}
