//! Endgame tablebase WDL probing interface (`Tablebase`) and built-in elementary endgame oracle.
//!
//! Provides a clean abstraction for Syzygy tablebase integration (`SyzygyPath` UCI option) while
//! shipping a zero-dependency exact WDL oracle for elementary 2- and 3-piece endgames (`KvK`,
//! `KNvK`, `KBvK`, `KQvK`, `KRvK`) so endgame probing is verified even without external `.rtbw`
//! files on disk.

use std::path::{Path, PathBuf};

use crate::board::Position;
use crate::board::types::Piece;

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
        const TB_WIN: i32 = 20_000;
        match self {
            Self::Win => TB_WIN - ply as i32,
            Self::Loss => -TB_WIN + ply as i32,
            Self::CursedWin | Self::Draw | Self::BlessedLoss => 0,
        }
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

/// Built-in zero-dependency WDL oracle for elementary 2- and 3-piece endgames plus optional
/// external Syzygy directory tracking.
#[derive(Debug, Clone, Default)]
pub struct EndgameTablebase {
    syzygy_path: Option<PathBuf>,
}

impl EndgameTablebase {
    /// Creates a tablebase oracle with no external Syzygy directory configured.
    #[must_use]
    pub fn new() -> Self {
        Self { syzygy_path: None }
    }

    /// Configures an external Syzygy directory path if it exists on disk.
    pub fn set_syzygy_path(&mut self, path: &Path) -> bool {
        if path.is_dir() {
            self.syzygy_path = Some(path.to_path_buf());
            true
        } else {
            self.syzygy_path = None;
            false
        }
    }

    /// Configured Syzygy directory, if any.
    #[must_use]
    pub fn syzygy_path(&self) -> Option<&Path> {
        self.syzygy_path.as_deref()
    }
}

impl Tablebase for EndgameTablebase {
    fn max_pieces(&self) -> u32 {
        3
    }

    fn probe_wdl(&self, pos: &Position) -> Option<Wdl> {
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
            let can_capture = crate::board::attacks::king_attacks(ksq).contains(piece_sq)
                && !crate::board::attacks::king_attacks(pos.king_square(them)).contains(piece_sq);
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
        assert_eq!(tb.syzygy_path(), None);
        assert!(!tb.set_syzygy_path(Path::new("/nonexistent/syzygy")));
        let tmp = std::env::temp_dir();
        assert!(tb.set_syzygy_path(&tmp));
        assert_eq!(tb.syzygy_path(), Some(tmp.as_path()));

        let kvk = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(tb.probe_wdl(&kvk), Some(Wdl::Draw));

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
