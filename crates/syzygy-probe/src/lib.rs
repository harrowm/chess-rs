//! # `syzygy-probe`
//!
//! A **zero-`unsafe` (`#![forbid(unsafe_code)]`), zero-dependency, clean-room pure Rust** prober
//! for 3–7 piece Syzygy chess endgame tablebases (`.rtbw` WDL and `.rtbz` DTZ).
//!
//! ## Design Highlights
//! - **`#![forbid(unsafe_code)]` & zero runtime dependencies:** No `libc`, no `malloc`/`free`,
//!   no `static mut`, no `mmap` UB, and no C/c2rust bindings.
//! - **Lock-free multi-threaded probing:** `SyzygyTables` is `Send + Sync` (shareable across Lazy
//!   SMP threads via `Arc<SyzygyTables>`). Tables parse lazily via `OnceLock`, and disk mode uses
//!   safe positioned I/O (`FileExt::read_at` / `seek_read`) with zero mutex contention.
//! - **Two storage modes:** [`StorageMode::Disk`] (tiny RAM footprint for 6–7 piece tables) and
//!   [`StorageMode::Memory`] (entire files cached in RAM for ultra-low latency).
//! - **Defensive parsing:** Every header offset, Huffman code, Re-Pair grammar edge, and block
//!   index is bounds- and cycle-checked, returning `Err(SyzygyError::CorruptTable(_))` rather than
//!   panicking or crashing on corrupt/truncated files.
//! - **Batteries included (or bring your own attack tables):** Works out of the box with
//!   [`BuiltInAdapter`], or plug in your chess engine's attack tables via [`BoardAdapter`].
//!
//! ## Quick Start
//! ```no_run
//! use syzygy_probe::{Position, StorageMode, SyzygyTables};
//!
//! let mut tb = SyzygyTables::new();
//! tb.add_directory("/path/to/syzygy", StorageMode::Disk)?;
//!
//! let pos = Position::from_fen("8/8/8/4k3/8/8/4Q3/4K3 w - - 0 1")?;
//! let wdl = tb.probe_wdl(&pos)?;
//! let root = tb.probe_root_dtz(&pos)?;
//! println!("WDL={wdl:?}, DTZ={}, best={:?}", root.dtz, root.best_move);
//! # Ok::<(), syzygy_probe::SyzygyError>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod encoding;
mod movegen;
mod pairs;
mod probe;
mod table;
mod types;

use std::marker::PhantomData;
use std::path::Path;

use crate::probe::{probe_dtz_inner, probe_root_dtz_inner, probe_root_wdl_inner, probe_wdl_inner};
use crate::table::TableRegistry;

pub use crate::types::{
    BoardAdapter, BuiltInAdapter, Color, MaterialKey, Move, Piece, Position, RootMove,
    RootProbeResult, Square, StorageMode, SyzygyError, Wdl,
};

/// Syzygy 3–7 piece endgame tablebase prober.
///
/// Parameterized by [`BoardAdapter`] (defaults to [`BuiltInAdapter`], which needs no external
/// move generator). Completely `Send + Sync` with zero global mutable state.
#[derive(Debug)]
pub struct SyzygyTables<A: BoardAdapter = BuiltInAdapter> {
    registry: TableRegistry,
    _adapter: PhantomData<fn() -> A>,
}

impl Default for SyzygyTables<BuiltInAdapter> {
    fn default() -> Self {
        Self::new()
    }
}

impl SyzygyTables<BuiltInAdapter> {
    /// Creates an empty tablebase collection using the built-in safe-Rust attack generator.
    #[must_use]
    pub fn new() -> Self {
        Self::with_adapter()
    }
}

impl<A: BoardAdapter> SyzygyTables<A> {
    /// Creates an empty tablebase collection using a custom [`BoardAdapter`].
    #[must_use]
    pub fn with_adapter() -> Self {
        Self {
            registry: TableRegistry::new(),
            _adapter: PhantomData,
        }
    }

    /// Scans `dir` for `.rtbw` and `.rtbz` files and registers them using `mode`.
    ///
    /// Returns the number of tablebase files registered from `dir`.
    pub fn add_directory<P: AsRef<Path>>(
        &mut self,
        dir: P,
        mode: StorageMode,
    ) -> Result<usize, SyzygyError> {
        self.registry.add_directory(dir.as_ref(), mode)
    }

    /// Scans one or more directories separated by `:` (Unix) or `;` (Windows).
    ///
    /// Returns the total number of tablebase files registered across all existing directories.
    pub fn add_paths(&mut self, paths: &str, mode: StorageMode) -> Result<usize, SyzygyError> {
        let sep = if cfg!(windows) { ';' } else { ':' };
        let mut total = 0usize;
        for raw in paths.split(sep).map(str::trim).filter(|s| !s.is_empty()) {
            let p = Path::new(raw);
            if p.is_dir() {
                total += self.add_directory(p, mode)?;
            }
        }
        Ok(total)
    }

    /// Registers an in-memory `.rtbw` WDL table (e.g. `table_name = "KQvK"`).
    pub fn add_wdl_bytes(&mut self, table_name: &str, bytes: Vec<u8>) -> Result<(), SyzygyError> {
        self.registry.add_wdl_bytes(table_name, bytes)
    }

    /// Registers an in-memory `.rtbz` DTZ table (e.g. `table_name = "KQvK"`).
    pub fn add_dtz_bytes(&mut self, table_name: &str, bytes: Vec<u8>) -> Result<(), SyzygyError> {
        self.registry.add_dtz_bytes(table_name, bytes)
    }

    /// Maximum piece count covered by registered WDL tables (`0` if none are registered).
    #[inline]
    #[must_use]
    pub fn max_pieces(&self) -> u32 {
        self.registry.max_pieces()
    }

    /// Number of registered `.rtbw` WDL tables.
    #[inline]
    #[must_use]
    pub fn wdl_table_count(&self) -> usize {
        self.registry.wdl_count()
    }

    /// Number of registered `.rtbz` DTZ tables.
    #[inline]
    #[must_use]
    pub fn dtz_table_count(&self) -> usize {
        self.registry.dtz_count()
    }

    /// Probes the exact Win/Draw/Loss outcome for `pos` (ignoring `pos.rule50` clock).
    ///
    /// Thread-safe and lock-free after initial table header load; suitable for Lazy SMP in-search
    /// probing.
    pub fn probe_wdl(&self, pos: &Position) -> Result<Wdl, SyzygyError> {
        let pieces = pos.piece_count();
        if pieces <= 2 {
            pos.validate()?;
            return Ok(Wdl::Draw);
        }
        if pieces > self.max_pieces() || pieces > 7 {
            return Err(SyzygyError::TooManyPieces);
        }
        let (wdl, _) = probe_wdl_inner::<A>(&self.registry, pos)?;
        Wdl::from_i32(wdl)
            .ok_or_else(|| SyzygyError::CorruptTable(format!("out-of-range WDL {wdl}")))
    }

    /// Probes the exact signed Distance-To-Zero (DTZ) in plies for `pos`.
    ///
    /// - `> 0`: winning in `dtz` plies (`1..=100` unconditional win, `>= 101` cursed win)
    /// - `0`: exact draw
    /// - `< 0`: losing in `-dtz` plies (`-100..=-1` unconditional loss, `<= -101` blessed loss)
    pub fn probe_dtz(&self, pos: &Position) -> Result<i32, SyzygyError> {
        let pieces = pos.piece_count();
        if pieces <= 2 {
            pos.validate()?;
            return Ok(0);
        }
        if pieces > self.max_pieces() || pieces > 7 {
            return Err(SyzygyError::TooManyPieces);
        }
        probe_dtz_inner::<A>(&self.registry, pos)
    }

    /// Probes all legal root moves using DTZ tables and returns the optimal move + sorted move list.
    ///
    /// Respects `pos.rule50` (50-move clock) and handles checkmate, stalemate, en passant,
    /// promotions, and cursed-win / blessed-loss boundaries.
    pub fn probe_root_dtz(&self, pos: &Position) -> Result<RootProbeResult, SyzygyError> {
        self.probe_root_dtz_with_options(pos, false, true)
    }

    /// Probes all legal root moves using DTZ tables with explicit `has_repeated` and `use_rule50` flags.
    pub fn probe_root_dtz_with_options(
        &self,
        pos: &Position,
        has_repeated: bool,
        use_rule50: bool,
    ) -> Result<RootProbeResult, SyzygyError> {
        let pieces = pos.piece_count();
        if pieces <= 2 {
            pos.validate()?;
            let moves = movegen::gen_legal::<A>(pos)
                .into_iter()
                .map(|mv| RootMove {
                    mv,
                    wdl: Wdl::Draw,
                    dtz: 0,
                    tb_rank: 0,
                })
                .collect::<Vec<_>>();
            let best_move = moves.first().map(|m| m.mv);
            return Ok(RootProbeResult {
                wdl: Wdl::Draw,
                dtz: 0,
                best_move,
                moves,
            });
        }
        if pieces > self.max_pieces() || pieces > 7 {
            return Err(SyzygyError::TooManyPieces);
        }
        probe_root_dtz_inner::<A>(&self.registry, pos, has_repeated, use_rule50)
    }

    /// Probes all legal root moves using WDL tables only (fallback when `.rtbz` files are absent).
    pub fn probe_root_wdl(
        &self,
        pos: &Position,
        use_rule50: bool,
    ) -> Result<Vec<RootMove>, SyzygyError> {
        let pieces = pos.piece_count();
        if pieces <= 2 {
            pos.validate()?;
            return Ok(movegen::gen_legal::<A>(pos)
                .into_iter()
                .map(|mv| RootMove {
                    mv,
                    wdl: Wdl::Draw,
                    dtz: 0,
                    tb_rank: 0,
                })
                .collect());
        }
        if pieces > self.max_pieces() || pieces > 7 {
            return Err(SyzygyError::TooManyPieces);
        }
        probe_root_wdl_inner::<A>(&self.registry, pos, use_rule50)
    }
}
