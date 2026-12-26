//! Endgame tablebase WDL/DTZ probing (`Tablebase`) powered by MIT-licensed pure-Rust `pyrrhic-rs`
//! (3–7 piece Syzygy `.rtbw` / `.rtbz` files via UCI `SyzygyPath`) plus a zero-dependency exact
//! WDL oracle for elementary 2- and 3-piece endgames (`KvK`, `KNvK`, `KBvK`, `KQvK`, `KRvK`).

use std::path::{Path, PathBuf};

use pyrrhic_rs::{
    Color as PyrrhicColor, DtzProbeValue, EngineAdapter, Piece as PyrrhicPiece, TableBases,
    WdlProbeResult,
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
    const fn from_pyrrhic(res: WdlProbeResult) -> Self {
        match res {
            WdlProbeResult::Win => Self::Win,
            WdlProbeResult::CursedWin => Self::CursedWin,
            WdlProbeResult::Draw => Self::Draw,
            WdlProbeResult::BlessedLoss => Self::BlessedLoss,
            WdlProbeResult::Loss => Self::Loss,
        }
    }
}

/// Pure-safe-Rust `pyrrhic_rs::EngineAdapter` bridging `chess-rs` bitboard attack tables.
#[derive(Debug, Clone, Copy)]
pub struct ChessRsAdapter;

impl EngineAdapter for ChessRsAdapter {
    #[inline]
    fn pawn_attacks(color: PyrrhicColor, square: u64) -> u64 {
        let Some(sq) = u8::try_from(square).ok().and_then(Square::from_u8) else {
            return 0;
        };
        let c = match color {
            PyrrhicColor::White => Color::White,
            PyrrhicColor::Black => Color::Black,
        };
        attacks::pawn_attacks(c, sq).0
    }

    #[inline]
    fn knight_attacks(square: u64) -> u64 {
        u8::try_from(square)
            .ok()
            .and_then(Square::from_u8)
            .map_or(0, |sq| attacks::knight_attacks(sq).0)
    }

    #[inline]
    fn bishop_attacks(square: u64, occupied: u64) -> u64 {
        u8::try_from(square)
            .ok()
            .and_then(Square::from_u8)
            .map_or(0, |sq| attacks::bishop_attacks(sq, Bitboard(occupied)).0)
    }

    #[inline]
    fn rook_attacks(square: u64, occupied: u64) -> u64 {
        u8::try_from(square)
            .ok()
            .and_then(Square::from_u8)
            .map_or(0, |sq| attacks::rook_attacks(sq, Bitboard(occupied)).0)
    }

    #[inline]
    fn queen_attacks(square: u64, occupied: u64) -> u64 {
        u8::try_from(square)
            .ok()
            .and_then(Square::from_u8)
            .map_or(0, |sq| attacks::queen_attacks(sq, Bitboard(occupied)).0)
    }

    #[inline]
    fn king_attacks(square: u64) -> u64 {
        u8::try_from(square)
            .ok()
            .and_then(Square::from_u8)
            .map_or(0, |sq| attacks::king_attacks(sq).0)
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

/// Syzygy 3–7 piece WDL/DTZ tablebase engine backed by `pyrrhic-rs` plus built-in 2/3-piece
/// elementary WDL fallback when no `.rtbw` files are loaded.
#[derive(Default)]
pub struct EndgameTablebase {
    syzygy_path: Option<PathBuf>,
    syzygy: Option<TableBases<ChessRsAdapter>>,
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

/// Scans colon/semicolon-separated path segments for `.rtbw` files and returns the maximum
/// piece count represented on disk (e.g. `KQvK.rtbw` -> 3, `KRBvKP.rtbw` -> 5; `0` if none).
fn scan_rtbw_max_pieces(path_spec: &str) -> u32 {
    let sep = if cfg!(windows) { ';' } else { ':' };
    let mut max_pieces = 0u32;
    for seg in path_spec.split(sep).filter(|s| !s.is_empty()) {
        let Ok(entries) = std::fs::read_dir(seg) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("rtbw"))
                && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
            {
                let pieces = stem
                    .bytes()
                    .filter(|&b| matches!(b, b'K' | b'Q' | b'R' | b'B' | b'N' | b'P'))
                    .count() as u32;
                max_pieces = max_pieces.max(pieces);
            }
        }
    }
    max_pieces
}

impl EndgameTablebase {
    /// Creates a tablebase oracle with no external Syzygy directory configured.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures an external Syzygy directory path if it exists on disk, loading `.rtbw`/`.rtbz`
    /// tables via `pyrrhic-rs` when present.
    pub fn set_syzygy_path(&mut self, path: &Path) -> bool {
        // Release any previously initialized pyrrhic singleton before re-initializing.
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
        let disk_max = scan_rtbw_max_pieces(&path_str);
        if disk_max >= 3
            && let Ok(tb) = TableBases::<ChessRsAdapter>::new(path_str.as_ref())
        {
            self.syzygy_max_pieces = tb.max_pieces().min(disk_max);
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

    /// Extracts the bitboards + state parameters expected by `pyrrhic-rs` from `pos`.
    #[inline]
    fn extract_pyrrhic_args(pos: &Position) -> (u64, u64, u64, u64, u64, u64, u64, u64, u32, bool) {
        let white = pos.color_bb(Color::White).0;
        let black = pos.color_bb(Color::Black).0;
        let kings = pos.kind_bb(Piece::King).0;
        let queens = pos.kind_bb(Piece::Queen).0;
        let rooks = pos.kind_bb(Piece::Rook).0;
        let bishops = pos.kind_bb(Piece::Bishop).0;
        let knights = pos.kind_bb(Piece::Knight).0;
        let pawns = pos.kind_bb(Piece::Pawn).0;
        let ep = pos.ep_square().map_or(0, |sq| sq.index() as u32);
        let turn = pos.side_to_move() == Color::White;
        (
            white, black, kings, queens, rooks, bishops, knights, pawns, ep, turn,
        )
    }

    /// Probes Syzygy WDL tables only (thread-safe for in-search Lazy SMP probes).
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
        let (w, b, k, q, r, bi, n, p, ep, turn) = Self::extract_pyrrhic_args(pos);
        tb.probe_wdl(w, b, k, q, r, bi, n, p, ep, turn)
            .ok()
            .map(Wdl::from_pyrrhic)
    }

    /// Probes Syzygy DTZ tables at the root (must be called before spawning SMP helpers) and
    /// returns `(best_legal_move, wdl, dtz_plies)`.
    #[must_use]
    pub fn probe_root_dtz(&self, pos: &Position) -> Option<(Move, Wdl, u16)> {
        let tb = self.syzygy.as_ref()?;
        let count = pos.occupied().count();
        if count > self.syzygy_max_pieces || pos.castling_rights().bits() != 0 {
            return None;
        }
        let (w, b, k, q, r, bi, n, p, ep, turn) = Self::extract_pyrrhic_args(pos);
        let res = tb
            .probe_root(
                w,
                b,
                k,
                q,
                r,
                bi,
                n,
                p,
                u32::from(pos.halfmove_clock()),
                ep,
                turn,
            )
            .ok()?;
        let DtzProbeValue::DtzResult(dtz) = res.root else {
            return None;
        };
        let from_sq = Square::from_u8(dtz.from_square)?;
        let to_sq = Square::from_u8(dtz.to_square)?;
        let promo = pyrrhic_promo(dtz.promotion);
        let mut legal = MoveList::new();
        pos.generate_legal(&mut legal);
        let matched = legal
            .as_slice()
            .iter()
            .copied()
            .find(|&mv| mv.from() == from_sq && mv.to() == to_sq && mv.promotion() == promo)?;
        Some((matched, Wdl::from_pyrrhic(dtz.wdl), dtz.dtz))
    }
}

/// Maps `pyrrhic-rs` promotion piece enums to `chess-rs` `Option<Piece>`.
#[inline]
const fn pyrrhic_promo(p: PyrrhicPiece) -> Option<Piece> {
    match p {
        PyrrhicPiece::Queen => Some(Piece::Queen),
        PyrrhicPiece::Rook => Some(Piece::Rook),
        PyrrhicPiece::Bishop => Some(Piece::Bishop),
        PyrrhicPiece::Knight => Some(Piece::Knight),
        PyrrhicPiece::Pawn | PyrrhicPiece::King => None,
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
        assert_ne!(ChessRsAdapter::pawn_attacks(PyrrhicColor::White, 12), 0);
        assert_ne!(ChessRsAdapter::pawn_attacks(PyrrhicColor::Black, 52), 0);
        assert_eq!(ChessRsAdapter::pawn_attacks(PyrrhicColor::White, 99), 0);
        assert_ne!(ChessRsAdapter::knight_attacks(1), 0);
        assert_ne!(ChessRsAdapter::bishop_attacks(27, 0), 0);
        assert_ne!(ChessRsAdapter::rook_attacks(0, 0), 0);
        assert_ne!(ChessRsAdapter::queen_attacks(27, 0), 0);
        assert_ne!(ChessRsAdapter::king_attacks(4), 0);
        assert_eq!(Wdl::from_pyrrhic(WdlProbeResult::Win), Wdl::Win);
        assert_eq!(Wdl::from_pyrrhic(WdlProbeResult::CursedWin), Wdl::CursedWin);
        assert_eq!(Wdl::from_pyrrhic(WdlProbeResult::Draw), Wdl::Draw);
        assert_eq!(
            Wdl::from_pyrrhic(WdlProbeResult::BlessedLoss),
            Wdl::BlessedLoss
        );
        assert_eq!(Wdl::from_pyrrhic(WdlProbeResult::Loss), Wdl::Loss);
        assert_eq!(pyrrhic_promo(PyrrhicPiece::Queen), Some(Piece::Queen));
        assert_eq!(pyrrhic_promo(PyrrhicPiece::Rook), Some(Piece::Rook));
        assert_eq!(pyrrhic_promo(PyrrhicPiece::Bishop), Some(Piece::Bishop));
        assert_eq!(pyrrhic_promo(PyrrhicPiece::Knight), Some(Piece::Knight));
        assert_eq!(pyrrhic_promo(PyrrhicPiece::Pawn), None);
        assert_eq!(pyrrhic_promo(PyrrhicPiece::King), None);
        assert_eq!(scan_rtbw_max_pieces("/nonexistent/syzygy"), 0);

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
    }
}
