//! High-level chess engine controller holding board state, transposition table, and search control.

pub mod bench;
pub mod book;
pub mod datagen;
pub mod polyglot;
pub mod sprt;
pub mod tablebase;
pub mod time;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ChessError;
use crate::board::Position;
use crate::board::moves::Move;
use crate::engine::book::OpeningBook;
use crate::engine::tablebase::EndgameTablebase;
use crate::eval::hce::HceEvaluator;
use crate::eval::nnue::NnueEvaluator;
use crate::search::history::HistoryTables;
use crate::search::smp::search_smp_with_heuristics_and_tb;
use crate::search::tt::TranspositionTable;
use crate::search::{IterationInfo, SearchConfig, SearchLimits, SearchResult};

/// Stateful chess engine combining current `Position`, repetition history, TT, and search control.
#[derive(Debug)]
pub struct Engine {
    pos: Position,
    history: Vec<u64>,
    tt: Arc<TranspositionTable>,
    hce: HceEvaluator,
    heuristics: Option<HistoryTables>,
    heuristics_dirty: bool,
    stop: Arc<AtomicBool>,
    pub config: SearchConfig,
    pub hash_mb: usize,
    pub threads: usize,
    pub move_overhead_ms: u64,
    pub use_nnue: bool,
    pub nnue: NnueEvaluator,
    pub own_book: bool,
    pub book: Option<OpeningBook>,
    pub tablebase: EndgameTablebase,
    pub syzygy_probe_depth: u8,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    /// Creates an engine initialized to the standard starting position with a 16 MB TT.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pos: Position::startpos(),
            history: Vec::with_capacity(256),
            tt: Arc::new(TranspositionTable::with_mb(16)),
            hce: HceEvaluator::default(),
            heuristics: Some(HistoryTables::new()),
            heuristics_dirty: false,
            stop: Arc::new(AtomicBool::new(false)),
            config: SearchConfig::default(),
            hash_mb: 16,
            threads: 1,
            move_overhead_ms: 10,
            use_nnue: true,
            nnue: NnueEvaluator::default(),
            own_book: true,
            book: None,
            tablebase: EndgameTablebase::new(),
            syzygy_probe_depth: 1,
        }
    }

    /// Resizes the transposition table to `mb` megabytes.
    pub fn set_hash_mb(&mut self, mb: usize) {
        self.hash_mb = mb;
        self.tt = Arc::new(TranspositionTable::with_mb(mb));
    }

    /// Clears the transposition table.
    pub fn clear_hash(&self) {
        self.tt.clear();
    }

    /// Loads a Polyglot `.bin` opening book from disk.
    pub fn load_book(&mut self, path: &Path) -> Result<usize, ChessError> {
        let book = OpeningBook::from_file(path)?;
        let count = book.len();
        self.book = Some(book);
        Ok(count)
    }

    /// Clears any loaded opening book.
    pub fn clear_book(&mut self) {
        self.book = None;
    }

    /// Configures external Syzygy tablebase directories and returns the max piece count loaded.
    pub fn set_syzygy_path(&mut self, path: &Path) -> (bool, u32) {
        let ok = self.tablebase.set_syzygy_path(path);
        (ok, self.tablebase.syzygy_max_pieces())
    }

    /// Resets game state and clears the transposition table and move-ordering history (`ucinewgame`).
    pub fn new_game(&mut self) {
        self.pos = Position::startpos();
        self.history.clear();
        self.tt.clear();
        if let Some(h) = &mut self.heuristics {
            h.clear();
        }
        self.heuristics_dirty = false;
        self.stop.store(false, Ordering::Relaxed);
    }

    /// Sets the position from a `Position` and applies a sequence of UCI move strings.
    pub fn set_position(&mut self, pos: Position, uci_moves: &[String]) -> Result<(), ChessError> {
        self.pos = pos;
        self.history.clear();
        for mv_str in uci_moves {
            let mv = self.pos.parse_uci_move(mv_str)?;
            self.history.push(self.pos.hash());
            let _ = self.pos.make_move(mv);
        }
        Ok(())
    }

    /// Current board position.
    #[inline]
    #[must_use]
    pub fn position(&self) -> &Position {
        &self.pos
    }

    /// Mutable access to the current position.
    #[inline]
    pub fn position_mut(&mut self) -> &mut Position {
        &mut self.pos
    }

    /// Cooperative stop signal handle.
    #[inline]
    #[must_use]
    pub fn stop_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    /// Requests an active search to stop as soon as possible.
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Runs a search from the current position under `limits`.
    pub fn search<F>(&mut self, limits: SearchLimits, mut on_info: F) -> SearchResult
    where
        F: FnMut(&IterationInfo),
    {
        self.search_dyn(limits, &mut on_info)
    }

    fn search_dyn(
        &mut self,
        limits: SearchLimits,
        on_info: &mut dyn FnMut(&IterationInfo),
    ) -> SearchResult {
        self.stop.store(false, Ordering::Relaxed);
        // Probe opening book first when enabled (skip on explicit fixed-depth/node analysis).
        if self.own_book
            && limits.max_depth.is_none()
            && limits.max_nodes.is_none()
            && let Some(ref book) = self.book
            && let Some(book_move) = book.probe_weighted(&self.pos)
        {
            let info = IterationInfo {
                depth: 1,
                score: 0,
                nodes: 1,
                elapsed_ms: 0,
                hashfull: self.tt.hashfull(),
                pv: vec![book_move],
            };
            on_info(&info);
            return SearchResult {
                best_move: book_move,
                score: 0,
                depth: 1,
                nodes: 1,
                pv: vec![book_move],
            };
        }
        // Probe Syzygy DTZ tablebases at root when loaded (skip during ponder or explicit analysis).
        if limits.max_depth.is_none()
            && limits.max_nodes.is_none()
            && limits.ponder.is_none()
            && self.tablebase.has_syzygy()
            && let Some((tb_move, wdl, _dtz)) = self.tablebase.probe_root_dtz(&self.pos)
        {
            let score = wdl.to_score(0);
            let info = IterationInfo {
                depth: 1,
                score,
                nodes: 1,
                elapsed_ms: 0,
                hashfull: self.tt.hashfull(),
                pv: vec![tb_move],
            };
            on_info(&info);
            return SearchResult {
                best_move: tb_move,
                score,
                depth: 1,
                nodes: 1,
                pv: vec![tb_move],
            };
        }
        let tb_ref = self.tablebase.has_syzygy().then_some(&self.tablebase);
        let heuristics = self.heuristics.take().unwrap_or_default();
        let dirty = self.heuristics_dirty;
        let (res, returned) = if self.use_nnue {
            search_smp_with_heuristics_and_tb(
                &mut self.pos,
                &self.nnue,
                &self.tt,
                self.config,
                Arc::clone(&self.stop),
                &self.history,
                limits,
                self.threads,
                heuristics,
                dirty,
                tb_ref,
                self.syzygy_probe_depth,
                on_info,
            )
        } else {
            search_smp_with_heuristics_and_tb(
                &mut self.pos,
                &self.hce,
                &self.tt,
                self.config,
                Arc::clone(&self.stop),
                &self.history,
                limits,
                self.threads,
                heuristics,
                dirty,
                tb_ref,
                self.syzygy_probe_depth,
                on_info,
            )
        };
        self.heuristics = Some(returned);
        self.heuristics_dirty = true;
        res
    }

    /// Applies a legal move directly to the engine's board and history.
    pub fn play_move(&mut self, mv: Move) {
        self.history.push(self.pos.hash());
        let _ = self.pos.make_move(mv);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_sets_position_resizes_hash_and_searches() {
        let mut eng = Engine::default();
        eng.set_hash_mb(1);
        eng.clear_hash();
        eng.set_position(
            Position::startpos(),
            &["e2e4".into(), "e7e5".into(), "g1f3".into()],
        )
        .unwrap();
        assert_eq!(eng.position().fullmove_number(), 2);

        let mut infos = Vec::new();
        let res = eng.search(
            SearchLimits {
                max_depth: Some(3),
                ..Default::default()
            },
            |info| infos.push(info.clone()),
        );
        assert!(!res.best_move.is_none());
        assert_eq!(infos.len(), 3);

        eng.play_move(res.best_move);
        eng.use_nnue = false;
        let hce_res = eng.search(
            SearchLimits {
                max_depth: Some(2),
                ..Default::default()
            },
            |_| {},
        );
        assert!(!hce_res.best_move.is_none());
        eng.request_stop();
        assert!(eng.stop_handle().load(Ordering::Relaxed));
        eng.new_game();
        assert_eq!(eng.position().to_fen(), Position::startpos().to_fen());
    }
}
