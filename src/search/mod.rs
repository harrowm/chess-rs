//! Principal Variation Search (PVS) with modern selectivity: Transposition Table, SEE,
//! aspiration windows, check extensions, RFP, razoring, NMP, IIR, LMR, LMP, and futility pruning.

pub mod history;
pub mod ordering;
pub mod params;
pub mod see;
pub mod smp;
pub mod tt;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::board::Position;
use crate::board::moves::{MAX_MOVES, Move, MoveList};
use crate::board::types::{Color, Piece, Square};
use crate::engine::tablebase::{EndgameTablebase, Wdl};
use crate::eval::Evaluator;
use crate::eval::nnue::{
    Acc, Finny, HIDDEN_SIZE, NnueNet, SMALL_HIDDEN_SIZE, SideDelta, king_bucket_and_mirror,
    side_delta_from_parts,
};
use crate::search::history::{ContKey, CorrKeys, HistoryTables, history_bonus};
use crate::search::ordering::{
    MovePicker, PlyScratch, pick_next, score_qsearch_evasions, score_qsearch_moves,
};
use crate::search::params::{
    FUTILITY_BASE, FUTILITY_MAX_DEPTH, FUTILITY_PER_DEPTH, HISTORY_PRUNE_MARGIN,
    HISTORY_PRUNE_MAX_DEPTH, IIR_MIN_DEPTH, LMP_MAX_DEPTH, NMP_MIN_DEPTH, PROBCUT_MARGIN,
    PROBCUT_MIN_DEPTH, RAZOR_MARGIN, RAZOR_MAX_DEPTH, RFP_MARGIN_PER_DEPTH, RFP_MAX_DEPTH,
    SEE_CAPTURE_MARGIN_PER_DEPTH, SEE_PRUNE_MAX_DEPTH, SEE_QUIET_MARGIN_SQ,
    SINGULAR_MARGIN_PER_DEPTH, SINGULAR_MIN_DEPTH, lmp_threshold, lmr_reduction,
};
use crate::search::see::{SEE_VALUE, see_ge};
use crate::search::tt::{Bound, TranspositionTable};

/// Search score bounds.
pub const INFINITY: i32 = 30_000;
pub const MATE_SCORE: i32 = 29_000;
pub const MATE_BOUND: i32 = 28_000;
pub const MAX_PLY: usize = 128;

/// Check stop condition every `STOP_CHECK_MASK + 1` nodes (2048).
const STOP_CHECK_MASK: u64 = 2047;

/// Configurable search feature flags (enables A/B SPRT testing of every search technique).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchConfig {
    pub use_tt: bool,
    pub use_pvs: bool,
    pub use_aspiration: bool,
    pub use_see_qsearch: bool,
    pub use_delta_pruning: bool,
    pub use_check_ext: bool,
    pub use_rfp: bool,
    pub use_razoring: bool,
    pub use_nmp: bool,
    pub use_iir: bool,
    pub use_lmr: bool,
    pub use_lmp: bool,
    pub use_futility: bool,
    pub use_see_pruning: bool,
    pub use_singular_ext: bool,
    pub use_probcut: bool,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            use_tt: true,
            use_pvs: true,
            use_aspiration: true,
            use_see_qsearch: true,
            use_delta_pruning: true,
            use_check_ext: true,
            use_rfp: true,
            use_razoring: true,
            use_nmp: true,
            use_iir: true,
            use_lmr: true,
            use_lmp: true,
            use_futility: true,
            use_see_pruning: true,
            use_singular_ext: true,
            use_probcut: true,
        }
    }
}

impl SearchConfig {
    /// Minimal M2-style configuration (alpha-beta + QSearch only).
    #[must_use]
    pub const fn m2_baseline() -> Self {
        Self {
            use_tt: false,
            use_pvs: false,
            use_aspiration: false,
            use_see_qsearch: false,
            use_delta_pruning: false,
            use_check_ext: false,
            use_rfp: false,
            use_razoring: false,
            use_nmp: false,
            use_iir: false,
            use_lmr: false,
            use_lmp: false,
            use_futility: false,
            use_see_pruning: false,
            use_singular_ext: false,
            use_probcut: false,
        }
    }

    /// M3 configuration (TT + PVS + Aspiration + SEE QSearch, without M4 pruning/extensions).
    #[must_use]
    pub const fn m3_baseline() -> Self {
        Self {
            use_tt: true,
            use_pvs: true,
            use_aspiration: true,
            use_see_qsearch: true,
            use_delta_pruning: true,
            use_check_ext: false,
            use_rfp: false,
            use_razoring: false,
            use_nmp: false,
            use_iir: false,
            use_lmr: false,
            use_lmp: false,
            use_futility: false,
            use_see_pruning: false,
            use_singular_ext: false,
            use_probcut: false,
        }
    }
}

/// Shared atomic coordination for UCI `go ponder` and `ponderhit`.
#[derive(Debug)]
pub struct PonderState {
    pondering: AtomicBool,
    hit_offset_ms: AtomicU64,
    started: Instant,
}

impl Default for PonderState {
    fn default() -> Self {
        Self::new()
    }
}

impl PonderState {
    /// Creates a new active ponder state starting now.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pondering: AtomicBool::new(true),
            hit_offset_ms: AtomicU64::new(0),
            started: Instant::now(),
        }
    }

    /// True while the engine is still pondering (before `ponderhit`).
    #[inline]
    #[must_use]
    pub fn is_pondering(&self) -> bool {
        self.pondering.load(Ordering::Acquire)
    }

    /// Transitions from pondering into live clock search (`ponderhit`).
    pub fn hit(&self) {
        let elapsed = self.started.elapsed().as_millis() as u64;
        self.hit_offset_ms.store(elapsed, Ordering::Release);
        self.pondering.store(false, Ordering::Release);
    }

    /// Elapsed milliseconds counted toward the live clock (excluding pre-`ponderhit` time).
    #[inline]
    #[must_use]
    pub fn effective_elapsed_ms(&self, search_start: Instant) -> u64 {
        let total = search_start.elapsed().as_millis() as u64;
        total.saturating_sub(self.hit_offset_ms.load(Ordering::Acquire))
    }
}

/// Limits governing a single search invocation.
#[derive(Debug, Clone, Default)]
pub struct SearchLimits {
    /// Maximum search depth in plies.
    pub max_depth: Option<u8>,
    /// Hard node limit.
    pub max_nodes: Option<u64>,
    /// Soft time budget (stop starting new iterations once exceeded).
    pub soft_time_ms: Option<u64>,
    /// Hard time budget (abort in-flight search once exceeded).
    pub hard_time_ms: Option<u64>,
    /// Optional active UCI ponder state (suppresses time cutoffs until `ponderhit`).
    pub ponder: Option<Arc<PonderState>>,
}

/// Summary of one completed iterative-deepening iteration (for UCI `info` reporting).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IterationInfo {
    pub depth: u8,
    pub score: i32,
    pub nodes: u64,
    pub elapsed_ms: u64,
    pub hashfull: u32,
    pub pv: Vec<Move>,
}

/// Final result returned by `Searcher::search`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchResult {
    pub best_move: Move,
    pub score: i32,
    pub depth: u8,
    pub nodes: u64,
    pub pv: Vec<Move>,
}

/// Converts a search score into UCI format (`cp <N>` or `mate <N>`).
#[must_use]
pub fn format_uci_score(score: i32) -> String {
    if score >= MATE_BOUND {
        let plies = MATE_SCORE - score;
        let moves = (plies + 1) / 2;
        format!("mate {moves}")
    } else if score <= -MATE_BOUND {
        let plies = MATE_SCORE + score;
        let moves = (plies + 1) / 2;
        format!("mate -{moves}")
    } else {
        format!("cp {score}")
    }
}

/// Converts a search score into calibrated per-mille `(win, draw, loss)` probabilities summing to
/// `1000`, for UCI `UCI_ShowWDL` (`info ... wdl W D L`).
#[must_use]
pub fn format_uci_wdl(score: i32) -> (u32, u32, u32) {
    const TB_WIN_THRESHOLD: i32 = 19_000;
    if score >= TB_WIN_THRESHOLD {
        return (1000, 0, 0);
    }
    if score <= -TB_WIN_THRESHOLD {
        return (0, 0, 1000);
    }
    // Logistic WDL model calibrated to NNUE EVAL_SCALE = 400:
    // ~50% win probability at +175 cp, ~87% draw rate at 0 cp, strictly symmetric.
    const A: f64 = 175.0;
    const B: f64 = 65.0;
    let s = f64::from(score);
    let win = (1000.0 / (1.0 + ((A - s) / B).exp()))
        .round()
        .clamp(0.0, 1000.0) as u32;
    let loss = (1000.0 / (1.0 + ((A + s) / B).exp()))
        .round()
        .clamp(0.0, 1000.0) as u32;
    let draw = 1000u32.saturating_sub(win + loss);
    (win, draw, loss)
}

/// Fixed-capacity triangular Principal Variation table.
struct PvTable {
    moves: [[Move; MAX_PLY]; MAX_PLY],
    len: [usize; MAX_PLY],
}

impl PvTable {
    fn new() -> Self {
        Self {
            moves: [[Move::NONE; MAX_PLY]; MAX_PLY],
            len: [0; MAX_PLY],
        }
    }

    #[inline]
    fn clear_ply(&mut self, ply: usize) {
        self.len[ply] = 0;
    }

    #[inline]
    fn update(&mut self, ply: usize, mv: Move) {
        self.moves[ply][0] = mv;
        let child_len = if ply + 1 < MAX_PLY {
            self.len[ply + 1].min(MAX_PLY - 1 - ply)
        } else {
            0
        };
        for i in 0..child_len {
            self.moves[ply][i + 1] = self.moves[ply + 1][i];
        }
        self.len[ply] = child_len + 1;
    }

    fn root_pv(&self) -> Vec<Move> {
        self.moves[0][..self.len[0]].to_vec()
    }
}

/// Compact un-encoded move record for deferred NNUE feature-delta extraction.
#[derive(Clone, Copy)]
struct PendingNnueMove {
    w_king: Square,
    b_king: Square,
    us: Color,
    attacker: Piece,
    victim: Option<Piece>,
    mv: Move,
}

impl PendingNnueMove {
    const NULL: Self = Self {
        w_king: Square::A1,
        b_king: Square::A1,
        us: Color::White,
        attacker: Piece::Pawn,
        victim: None,
        mv: Move::NONE,
    };
}

#[inline]
fn pending_delta(perspective: Color, pm: PendingNnueMove) -> SideDelta {
    if pm.mv.is_none() {
        SideDelta::Null
    } else {
        let king = match perspective {
            Color::White => pm.w_king,
            Color::Black => pm.b_king,
        };
        side_delta_from_parts(perspective, king, pm.us, pm.attacker, pm.mv, pm.victim)
    }
}

/// Lazy per-ply accumulator stack + Finny Table for a single NNUE width (`HL`), shared by
/// both the primary (Big) net and optional Stockfish-style Dual-Net Small Net (`HL = 128`).
struct LazyNnueStack<const HL: usize> {
    stack: Vec<Acc<HL>>,
    white_state: [u8; MAX_PLY],
    black_state: [u8; MAX_PLY],
    white_slot: [u8; MAX_PLY],
    black_slot: [u8; MAX_PLY],
    finny: Finny<HL>,
}

impl<const HL: usize> LazyNnueStack<HL> {
    fn new(net: &NnueNet<HL>) -> Self {
        Self {
            stack: vec![Acc::zeroed(); MAX_PLY],
            white_state: [0; MAX_PLY],
            black_state: [0; MAX_PLY],
            white_slot: std::array::from_fn(|i| i as u8),
            black_slot: std::array::from_fn(|i| i as u8),
            finny: Finny::new(net),
        }
    }

    fn init_root(&mut self, pos: &Position, net: &NnueNet<HL>) {
        self.finny
            .refresh_side(&mut self.stack[0].white, pos, Color::White, net);
        self.finny
            .refresh_side(&mut self.stack[0].black, pos, Color::Black, net);
        self.white_state[0] = 1;
        self.black_state[0] = 1;
        self.white_slot[0] = 0;
        self.black_slot[0] = 0;
    }

    #[inline]
    fn push_move(&mut self, next: usize, w_state: u8, b_state: u8) {
        self.white_slot[next] = next as u8;
        self.black_slot[next] = next as u8;
        self.white_state[next] = w_state;
        self.black_state[next] = b_state;
    }

    #[inline]
    fn push_null(&mut self, ply: usize) {
        let next = ply + 1;
        if self.white_state[ply] == 1 {
            self.white_slot[next] = self.white_slot[ply];
            self.white_state[next] = 1;
        } else {
            self.white_slot[next] = next as u8;
            self.white_state[next] = 0;
        }
        if self.black_state[ply] == 1 {
            self.black_slot[next] = self.black_slot[ply];
            self.black_state[next] = 1;
        } else {
            self.black_slot[next] = next as u8;
            self.black_state[next] = 0;
        }
    }

    #[inline]
    fn side_acc(acc: &Acc<HL>, perspective: Color) -> &[i16; HL] {
        match perspective {
            Color::White => &acc.white,
            Color::Black => &acc.black,
        }
    }

    #[inline]
    fn side_acc_mut(acc: &mut Acc<HL>, perspective: Color) -> &mut [i16; HL] {
        match perspective {
            Color::White => &mut acc.white,
            Color::Black => &mut acc.black,
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_side_slow(
        &mut self,
        moves: &[PendingNnueMove; MAX_PLY],
        pos: &Position,
        ply: usize,
        perspective: Color,
        is_stm: bool,
        bucket: usize,
        net: &NnueNet<HL>,
    ) -> i64 {
        let (states, slots) = match perspective {
            Color::White => (&mut self.white_state, &self.white_slot),
            Color::Black => (&mut self.black_state, &self.black_slot),
        };
        let mut k = ply;
        while states[k] == 0 {
            k -= 1;
        }
        if states[k] == 2 {
            let dst_slot = usize::from(slots[ply]);
            self.finny.refresh_side(
                Self::side_acc_mut(&mut self.stack[dst_slot], perspective),
                pos,
                perspective,
                net,
            );
            states[ply] = 1;
            return Acc::dot_side(
                Self::side_acc(&self.stack[dst_slot], perspective),
                is_stm,
                bucket,
                net,
            );
        }
        for p in k..ply - 1 {
            let src_slot = usize::from(slots[p]);
            let dst_slot = usize::from(slots[p + 1]);
            let delta = pending_delta(perspective, moves[p + 1]);
            let (left, right) = self.stack.split_at_mut(dst_slot);
            Acc::apply_side_delta(
                Self::side_acc_mut(&mut right[0], perspective),
                Self::side_acc(&left[src_slot], perspective),
                delta,
                net,
            );
            states[p + 1] = 1;
        }
        let src_slot = usize::from(slots[ply - 1]);
        let dst_slot = usize::from(slots[ply]);
        let delta = pending_delta(perspective, moves[ply]);
        let (left, right) = self.stack.split_at_mut(dst_slot);
        let dot = Acc::apply_side_delta_and_dot(
            Self::side_acc_mut(&mut right[0], perspective),
            Self::side_acc(&left[src_slot], perspective),
            delta,
            is_stm,
            bucket,
            net,
        );
        states[ply] = 1;
        dot
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_side<const LEAF: bool>(
        &mut self,
        moves: &[PendingNnueMove; MAX_PLY],
        pos: &Position,
        ply: usize,
        perspective: Color,
        is_stm: bool,
        bucket: usize,
        net: &NnueNet<HL>,
    ) -> i64 {
        let (state_ply, slot_ply, state_prev, slot_prev) = match perspective {
            Color::White => (
                self.white_state[ply],
                usize::from(self.white_slot[ply]),
                if ply > 0 {
                    self.white_state[ply - 1]
                } else {
                    0
                },
                if ply > 0 {
                    usize::from(self.white_slot[ply - 1])
                } else {
                    0
                },
            ),
            Color::Black => (
                self.black_state[ply],
                usize::from(self.black_slot[ply]),
                if ply > 0 {
                    self.black_state[ply - 1]
                } else {
                    0
                },
                if ply > 0 {
                    usize::from(self.black_slot[ply - 1])
                } else {
                    0
                },
            ),
        };
        if state_ply == 1 {
            return Acc::dot_side(
                Self::side_acc(&self.stack[slot_ply], perspective),
                is_stm,
                bucket,
                net,
            );
        }
        if state_ply == 0 && state_prev == 1 {
            let delta = pending_delta(perspective, moves[ply]);
            if LEAF
                && let Some(dot) = Acc::delta_and_dot_readonly(
                    Self::side_acc(&self.stack[slot_prev], perspective),
                    delta,
                    is_stm,
                    bucket,
                    net,
                )
            {
                return dot;
            }
            let (left, right) = self.stack.split_at_mut(slot_ply);
            let dot = Acc::apply_side_delta_and_dot(
                Self::side_acc_mut(&mut right[0], perspective),
                Self::side_acc(&left[slot_prev], perspective),
                delta,
                is_stm,
                bucket,
                net,
            );
            match perspective {
                Color::White => self.white_state[ply] = 1,
                Color::Black => self.black_state[ply] = 1,
            }
            return dot;
        }
        self.eval_side_slow(moves, pos, ply, perspective, is_stm, bucket, net)
    }

    #[inline]
    fn eval_raw<const LEAF: bool>(
        &mut self,
        moves: &[PendingNnueMove; MAX_PLY],
        pos: &Position,
        ply: usize,
        w_is_stm: bool,
        bucket: usize,
        net: &NnueNet<HL>,
    ) -> i32 {
        let white_dot =
            self.eval_side::<LEAF>(moves, pos, ply, Color::White, w_is_stm, bucket, net);
        let black_dot =
            self.eval_side::<LEAF>(moves, pos, ply, Color::Black, !w_is_stm, bucket, net);
        Acc::finalize_dots(white_dot + black_dot, bucket, net)
    }
}

/// Stateful PVS + TT + SEE + selectivity searcher.
pub struct Searcher<'a, E: Evaluator> {
    eval: &'a E,
    tt: &'a TranspositionTable,
    tablebase: Option<&'a EndgameTablebase>,
    tb_probe_depth: u8,
    config: SearchConfig,
    stop: Arc<AtomicBool>,
    external_stop: Option<Arc<AtomicBool>>,
    start_depth: u8,
    thread_id: usize,
    is_helper: bool,
    nodes: u64,
    aborted: bool,
    start_time: Instant,
    limits: SearchLimits,
    history_hashes: Vec<u64>,
    game_history_len: usize,
    heuristics: HistoryTables,
    heuristics_dirty: bool,
    static_evals: [i32; MAX_PLY],
    cont_keys: [ContKey; MAX_PLY],
    excluded_moves: [Move; MAX_PLY],
    se_counts: [u8; MAX_PLY],
    min_nmp_ply: usize,
    nnue_moves: [PendingNnueMove; MAX_PLY],
    nnue_big: Option<LazyNnueStack<HIDDEN_SIZE>>,
    nnue_small: Option<Box<LazyNnueStack<SMALL_HIDDEN_SIZE>>>,
    root_nodes: Box<[u64; 4096]>,
    // Intentionally boxed so `pop()`/`push()` moves an 8-byte pointer instead of 3.5 KB.
    #[allow(clippy::vec_box)]
    scratch_pool: Vec<Box<PlyScratch>>,
    pv: PvTable,
}

impl<'a, E: Evaluator> Searcher<'a, E> {
    /// Creates a new searcher bound to `eval`, shared `tt`, `stop` flag, and prior game hashes.
    #[must_use]
    pub fn new(
        eval: &'a E,
        tt: &'a TranspositionTable,
        stop: Arc<AtomicBool>,
        game_history: &[u64],
    ) -> Self {
        Self::with_config(eval, tt, SearchConfig::default(), stop, game_history)
    }

    /// Creates a searcher with an explicit `SearchConfig` (for A/B SPRT evaluation).
    #[must_use]
    pub fn with_config(
        eval: &'a E,
        tt: &'a TranspositionTable,
        config: SearchConfig,
        stop: Arc<AtomicBool>,
        game_history: &[u64],
    ) -> Self {
        Self::with_heuristics(
            eval,
            tt,
            config,
            stop,
            game_history,
            HistoryTables::new(),
            false,
        )
    }

    /// Creates a searcher reusing pre-allocated persistent `HistoryTables` across moves.
    #[must_use]
    pub fn with_heuristics(
        eval: &'a E,
        tt: &'a TranspositionTable,
        config: SearchConfig,
        stop: Arc<AtomicBool>,
        game_history: &[u64],
        heuristics: HistoryTables,
        heuristics_dirty: bool,
    ) -> Self {
        let nnue_big = eval.as_nnue().map(LazyNnueStack::new);
        let nnue_small = eval
            .as_small_nnue()
            .map(|(small, _)| Box::new(LazyNnueStack::new(small)));
        let mut history_hashes = Vec::with_capacity(game_history.len() + MAX_PLY + 8);
        history_hashes.extend_from_slice(game_history);
        Self {
            eval,
            tt,
            tablebase: None,
            tb_probe_depth: 1,
            config,
            stop,
            external_stop: None,
            start_depth: 1,
            thread_id: 0,
            is_helper: false,
            nodes: 0,
            aborted: false,
            start_time: Instant::now(),
            limits: SearchLimits::default(),
            history_hashes,
            game_history_len: game_history.len(),
            heuristics,
            heuristics_dirty,
            static_evals: [0; MAX_PLY],
            cont_keys: [ContKey::NONE; MAX_PLY],
            excluded_moves: [Move::NONE; MAX_PLY],
            se_counts: [0; MAX_PLY],
            min_nmp_ply: 0,
            nnue_moves: [PendingNnueMove::NULL; MAX_PLY],
            nnue_big,
            nnue_small,
            root_nodes: Box::new([0; 4096]),
            scratch_pool: (0..MAX_PLY + 32)
                .map(|_| Box::new(PlyScratch::new()))
                .collect(),
            pv: PvTable::new(),
        }
    }

    #[inline]
    fn acquire_scratch(&mut self) -> Box<PlyScratch> {
        self.scratch_pool
            .pop()
            .unwrap_or_else(|| Box::new(PlyScratch::new()))
    }

    /// Extracts the searcher's `HistoryTables` so the caller can reuse them on the next move.
    #[must_use]
    pub fn into_heuristics(self) -> HistoryTables {
        self.heuristics
    }

    /// Attaches an optional loaded Syzygy tablebase for in-search WDL probing.
    pub fn set_tablebase(&mut self, tb: Option<&'a EndgameTablebase>, probe_depth: u8) {
        self.tablebase = tb;
        self.tb_probe_depth = probe_depth.max(1);
    }

    /// Attaches a secondary cooperative stop flag (used by Lazy SMP helpers).
    pub fn set_external_stop(&mut self, flag: Arc<AtomicBool>) {
        self.external_stop = Some(flag);
    }

    /// Sets the starting iterative-deepening depth (used by Lazy SMP helpers for diversity).
    pub fn set_start_depth(&mut self, depth: u8) {
        self.start_depth = depth.max(1);
    }

    #[inline]
    fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
            || self
                .external_stop
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Relaxed))
    }

    /// Marks this searcher as a Lazy SMP helper with its 1-based worker ID (skips bumping
    /// shared TT generation and enables Stockfish-style depth-skip and aspiration diversity).
    pub fn set_helper(&mut self, is_helper: bool) {
        self.is_helper = is_helper;
    }

    /// Assigns the worker thread index (`0` = main thread, `1..` = Lazy SMP helpers).
    pub fn set_thread_id(&mut self, tid: usize) {
        self.thread_id = tid;
    }

    /// Runs iterative deepening with aspiration windows from `pos` under `limits`.
    pub fn search<F>(
        &mut self,
        pos: &mut Position,
        limits: SearchLimits,
        mut on_info: F,
    ) -> SearchResult
    where
        F: FnMut(&IterationInfo),
    {
        self.nodes = 0;
        self.aborted = false;
        self.min_nmp_ply = 0;
        self.start_time = Instant::now();
        self.limits = limits;
        self.root_nodes.fill(0);
        if self.heuristics_dirty {
            self.heuristics.age();
        }
        self.heuristics_dirty = true;
        if let Some(net) = self.eval.as_nnue() {
            self.nnue_big
                .as_mut()
                .expect("nnue_big initialized for NNUE")
                .init_root(pos, net);
            if let Some((small_net, _)) = self.eval.as_small_nnue()
                && let Some(small_stack) = self.nnue_small.as_mut()
            {
                small_stack.init_root(pos, small_net);
            }
        }
        if self.config.use_tt && !self.is_helper {
            self.tt.new_search();
        }

        let mut root_moves = MoveList::new();
        pos.generate_legal(&mut root_moves);
        if root_moves.is_empty() {
            return SearchResult {
                best_move: Move::NONE,
                score: if pos.in_check() { -MATE_SCORE } else { 0 },
                depth: 0,
                nodes: 0,
                pv: Vec::new(),
            };
        }

        let max_depth = self
            .limits
            .max_depth
            .unwrap_or((MAX_PLY - 1) as u8)
            .min((MAX_PLY - 1) as u8);
        let mut best_move = root_moves.as_slice()[0];
        let mut best_score = 0i32;
        let mut prev_score = 0i32;
        let mut stability = 0u8;
        let mut completed_depth = 0u8;
        let mut best_pv = vec![best_move];

        let first_depth = self.start_depth.min(max_depth);
        for depth in first_depth..=max_depth {
            if depth > first_depth && self.is_stopped() {
                break;
            }
            // Stockfish-style Lazy SMP helper depth-skip diversity: spread helper workers
            // across complementary depths so they populate distinct TT subtrees.
            if self.thread_id > 0 && depth >= 4 && depth < max_depth {
                const SKIP_SIZE: [usize; 8] = [1, 1, 2, 2, 2, 2, 3, 3];
                const SKIP_PHASE: [usize; 8] = [0, 1, 0, 1, 2, 3, 0, 1];
                let idx = (self.thread_id - 1) & 7;
                if ((usize::from(depth) + SKIP_PHASE[idx]) / SKIP_SIZE[idx]).is_multiple_of(2) {
                    continue;
                }
            }

            let score = if self.config.use_aspiration && depth >= 4 && best_score.abs() < MATE_BOUND
            {
                self.aspiration_search(pos, depth, best_score)
            } else {
                self.pvs(pos, depth, 0, -INFINITY, INFINITY, Move::NONE, true, false)
            };

            if self.aborted && depth > 1 {
                break;
            }
            let pv = self.pv.root_pv();
            if let Some(&first) = pv.first() {
                if first == best_move && depth > 1 {
                    stability = stability.saturating_add(1);
                } else {
                    stability = 0;
                }
                best_move = first;
                best_pv = pv;
            }
            let score_drop = if depth > 1 { prev_score - score } else { 0 };
            prev_score = score;
            best_score = score;
            completed_depth = depth;

            let info = IterationInfo {
                depth,
                score: best_score,
                nodes: self.nodes,
                elapsed_ms: self.start_time.elapsed().as_millis() as u64,
                hashfull: if self.config.use_tt {
                    self.tt.hashfull()
                } else {
                    0
                },
                pv: best_pv.clone(),
            };
            on_info(&info);

            if self.aborted {
                break;
            }
            if !self.is_pondering()
                && let Some(soft) = self.limits.soft_time_ms
            {
                let best_idx = (best_move.from().index() << 6) | best_move.to().index();
                let best_node_frac = Some(
                    (self.root_nodes[best_idx] as f64 / self.nodes.max(1) as f64).clamp(0.0, 1.0),
                );
                let eff_soft = adjusted_soft_limit(
                    soft,
                    self.limits.hard_time_ms,
                    depth,
                    stability,
                    score_drop,
                    best_node_frac,
                );
                if self.effective_elapsed_ms() >= eff_soft {
                    break;
                }
            }
            if !self.is_pondering()
                && self.limits.max_depth.is_none()
                && best_score.abs() >= MATE_BOUND
            {
                break;
            }
        }

        // UCI ponder compliance: never emit `bestmove` until `ponderhit` or `stop` arrives.
        while !self.is_helper && self.is_pondering() && !self.is_stopped() {
            std::thread::sleep(Duration::from_millis(1));
        }

        SearchResult {
            best_move,
            score: best_score,
            depth: completed_depth,
            nodes: self.nodes,
            pv: best_pv,
        }
    }

    #[inline]
    fn is_pondering(&self) -> bool {
        self.limits
            .ponder
            .as_ref()
            .is_some_and(|p| p.is_pondering())
    }

    #[inline]
    fn effective_elapsed_ms(&self) -> u64 {
        match &self.limits.ponder {
            Some(p) => p.effective_elapsed_ms(self.start_time),
            None => self.start_time.elapsed().as_millis() as u64,
        }
    }

    fn aspiration_search(&mut self, pos: &mut Position, depth: u8, prev_score: i32) -> i32 {
        let mut delta = 14i32 + ((self.thread_id % 3) as i32) * 6;
        let mut alpha = (prev_score - delta).max(-INFINITY);
        let mut beta = (prev_score + delta).min(INFINITY);
        let mut search_depth = depth;

        loop {
            let score = self.pvs(pos, search_depth, 0, alpha, beta, Move::NONE, true, false);
            if self.aborted {
                return score;
            }
            if score <= alpha {
                beta = (alpha + beta) / 2;
                alpha = (alpha - delta).max(-INFINITY);
                search_depth = depth;
            } else if score >= beta {
                beta = (beta + delta).min(INFINITY);
                search_depth = search_depth.saturating_sub(1).max(1);
            } else {
                return score;
            }
            delta += delta / 2;
            if delta > 800 {
                alpha = -INFINITY;
                beta = INFINITY;
                search_depth = depth;
            }
        }
    }

    #[inline]
    fn check_abort(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if (self.nodes & STOP_CHECK_MASK) == 0 {
            if self.is_stopped() {
                self.aborted = true;
                return true;
            }
            if let Some(max_nodes) = self.limits.max_nodes
                && self.nodes >= max_nodes
            {
                self.aborted = true;
                return true;
            }
            if !self.is_pondering()
                && let Some(hard) = self.limits.hard_time_ms
                && self.effective_elapsed_ms() >= hard
            {
                self.aborted = true;
                return true;
            }
        }
        false
    }

    /// Detects repetition draws: a single repeat inside the search tree counts as a draw (2-fold),
    /// while positions strictly in pre-root game history require two prior occurrences (3-fold).
    #[inline]
    fn is_repetition(&self, pos: &Position) -> bool {
        let len = self.history_hashes.len();
        let lookback = (pos.halfmove_clock() as usize).min(len);
        let target = pos.hash();
        let mut prior_game_hits = 0u8;
        let mut step = 2usize;
        while step <= lookback {
            let idx = len - step;
            if self.history_hashes[idx] == target {
                if idx >= self.game_history_len {
                    return true;
                }
                prior_game_hits += 1;
                if prior_game_hits >= 2 {
                    return true;
                }
            }
            step += 2;
        }
        false
    }

    #[inline]
    fn eval_pos(&mut self, pos: &Position, ply: usize) -> i32 {
        self.eval_pos_inner::<false>(pos, ply)
    }

    #[inline]
    fn eval_pos_leaf(&mut self, pos: &Position, ply: usize) -> i32 {
        self.eval_pos_inner::<true>(pos, ply)
    }

    #[inline]
    fn eval_pos_inner<const LEAF: bool>(&mut self, pos: &Position, ply: usize) -> i32 {
        if let Some(net) = self.eval.as_nnue() {
            let bucket = crate::eval::nnue::output_bucket(pos.occupied().count());
            let w_is_stm = pos.side_to_move() == Color::White;
            if let Some((small_net, threshold)) = self.eval.as_small_nnue()
                && let Some(small_stack) = self.nnue_small.as_mut()
            {
                let sraw = small_stack.eval_raw::<LEAF>(
                    &self.nnue_moves,
                    pos,
                    ply,
                    w_is_stm,
                    bucket,
                    small_net,
                );
                if sraw.abs() >= threshold {
                    return crate::eval::nnue::scale_eval(sraw, pos);
                }
            }
            let big_stack = self
                .nnue_big
                .as_mut()
                .expect("nnue_big initialized for NNUE");
            let raw = big_stack.eval_raw::<LEAF>(&self.nnue_moves, pos, ply, w_is_stm, bucket, net);
            crate::eval::nnue::scale_eval(raw, pos)
        } else {
            self.eval.evaluate(pos)
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn record_nnue_move(
        &mut self,
        w_king: Square,
        b_king: Square,
        us: Color,
        attacker: Piece,
        mv: Move,
        victim: Option<Piece>,
        ply: usize,
    ) {
        if self.eval.as_nnue().is_some() && ply + 1 < MAX_PLY {
            let next = ply + 1;
            self.nnue_moves[next] = PendingNnueMove {
                w_king,
                b_king,
                us,
                attacker,
                victim,
                mv,
            };
            let (w_state, b_state) = if attacker == Piece::King {
                let to = mv.to();
                if us == Color::White {
                    let ws = if king_bucket_and_mirror(Color::White, to)
                        != king_bucket_and_mirror(Color::White, w_king)
                    {
                        2
                    } else {
                        0
                    };
                    (ws, 0)
                } else {
                    let bs = if king_bucket_and_mirror(Color::Black, to)
                        != king_bucket_and_mirror(Color::Black, b_king)
                    {
                        2
                    } else {
                        0
                    };
                    (0, bs)
                }
            } else {
                (0, 0)
            };
            if let Some(big) = self.nnue_big.as_mut() {
                big.push_move(next, w_state, b_state);
            }
            if let Some(small) = self.nnue_small.as_mut() {
                small.push_move(next, w_state, b_state);
            }
        }
    }

    #[inline]
    fn push_nnue_null(&mut self, ply: usize) {
        if self.eval.as_nnue().is_some() && ply + 1 < MAX_PLY {
            self.nnue_moves[ply + 1] = PendingNnueMove::NULL;
            if let Some(big) = self.nnue_big.as_mut() {
                big.push_null(ply);
            }
            if let Some(small) = self.nnue_small.as_mut() {
                small.push_null(ply);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pvs(
        &mut self,
        pos: &mut Position,
        mut depth: u8,
        ply: usize,
        mut alpha: i32,
        mut beta: i32,
        prev_move: Move,
        allow_null: bool,
        cut_node: bool,
    ) -> i32 {
        self.pv.clear_ply(ply);

        if ply >= MAX_PLY - 1 {
            return self.eval_pos(pos, ply);
        }

        let is_root = ply == 0;
        let is_pv = beta - alpha > 1;
        let in_check = pos.in_check();

        if !is_root {
            if pos.is_insufficient_material() || self.is_repetition(pos) {
                return 0;
            }
            if pos.is_fifty_move_draw() {
                // FIDE rule: checkmate on move 50 (halfmove_clock == 100) overrides the 50-move draw.
                if in_check {
                    let mut check_moves = MoveList::new();
                    pos.generate_legal(&mut check_moves);
                    if check_moves.is_empty() {
                        return -MATE_SCORE + ply as i32;
                    }
                }
                return 0;
            }
        }

        // Mate-distance pruning.
        if !is_root {
            alpha = alpha.max(-MATE_SCORE + ply as i32);
            beta = beta.min(MATE_SCORE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        // Check extension: extend depth when escaping check to avoid horizon blunders.
        if self.config.use_check_ext && in_check && depth < (MAX_PLY - 2) as u8 {
            depth += 1;
        }

        if depth == 0 {
            return self.quiescence(pos, ply, alpha, beta);
        }

        if self.check_abort() {
            return 0;
        }
        self.nodes += 1;

        let orig_alpha = alpha;
        let hash = pos.hash();
        let excluded = self.excluded_moves[ply];
        let mut tt_move = Move::NONE;
        let mut tt_eval = None;
        let mut tt_hit_score = None;
        let mut tt_depth = 0u8;
        let mut tt_bound = None;
        let mut tt_score = 0i32;
        let mut tt_pv = is_pv;

        if self.config.use_tt
            && excluded.is_none()
            && let Some(hit) = self.tt.probe(hash, ply)
        {
            tt_move = hit.best_move;
            tt_eval = hit.static_eval;
            tt_depth = hit.depth;
            tt_bound = Some(hit.bound);
            tt_score = hit.score;
            tt_pv |= hit.tt_pv;
            if hit.score.abs() < MATE_BOUND {
                tt_hit_score = Some((hit.score, hit.bound));
            }
            if !is_pv && hit.depth >= depth {
                match hit.bound {
                    Bound::Exact => return hit.score,
                    Bound::Lower if hit.score >= beta => return hit.score,
                    Bound::Upper if hit.score <= alpha => return hit.score,
                    _ => {}
                }
            }
        }

        // In-search Syzygy WDL tablebase probe (active only when external .rtbw tables are loaded).
        if !is_root
            && excluded.is_none()
            && depth >= self.tb_probe_depth
            && let Some(tb) = self.tablebase
            && let Some(wdl) = tb.probe_syzygy_wdl(pos)
        {
            let (tb_score, tb_bound) = match wdl {
                Wdl::Win => (wdl.to_score(ply), Bound::Lower),
                Wdl::Loss => (wdl.to_score(ply), Bound::Upper),
                Wdl::Draw | Wdl::CursedWin | Wdl::BlessedLoss => (0, Bound::Exact),
            };
            if self.config.use_tt {
                self.tt.store(
                    hash,
                    ply,
                    Move::NONE,
                    tb_score,
                    None,
                    depth,
                    tb_bound,
                    tt_pv,
                );
            }
            return tb_score;
        }

        // Static evaluation + multi-factor correction history + improving heuristic.
        let us = pos.side_to_move();
        let pawn_hash = pos.pawn_hash();
        let prev1 = if ply >= 1 {
            self.cont_keys[ply - 1]
        } else {
            ContKey::NONE
        };
        let prev2 = if ply >= 2 {
            self.cont_keys[ply - 2]
        } else {
            ContKey::NONE
        };
        let corr_keys = CorrKeys {
            pawn: pawn_hash,
            non_pawn: [
                pos.non_pawn_hash(crate::board::types::Color::White),
                pos.non_pawn_hash(crate::board::types::Color::Black),
            ],
            minor: pos.minor_hash(),
            major: pos.major_hash(),
            prev1,
            prev2,
        };
        let raw_eval = if in_check {
            -INFINITY
        } else {
            tt_eval.unwrap_or_else(|| self.eval_pos(pos, ply))
        };
        let corrected_eval = if in_check {
            -INFINITY
        } else {
            (raw_eval + self.heuristics.eval_correction(us, corr_keys))
                .clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
        };
        self.static_evals[ply] = corrected_eval;
        let improving = if in_check {
            false
        } else if ply >= 2 && self.static_evals[ply - 2] != -INFINITY {
            corrected_eval > self.static_evals[ply - 2]
        } else if ply >= 4 && self.static_evals[ply - 4] != -INFINITY {
            corrected_eval > self.static_evals[ply - 4]
        } else {
            false
        };

        // Refine static eval using a tighter TT bound when available (improves pruning precision).
        let mut static_eval = corrected_eval;
        if !in_check && let Some((score, bound)) = tt_hit_score {
            match bound {
                Bound::Exact => static_eval = score,
                Bound::Lower if score > static_eval => static_eval = score,
                Bound::Upper if score < static_eval => static_eval = score,
                _ => {}
            }
        }

        // Whole-node pruning (only on non-PV nodes outside check and mate bounds).
        if !is_pv && !in_check && beta.abs() < MATE_BOUND {
            // 1. Reverse Futility Pruning (Static Null Move Pruning).
            if self.config.use_rfp && depth <= RFP_MAX_DEPTH {
                let eff_depth = i32::from(depth) - i32::from(improving);
                let margin = RFP_MARGIN_PER_DEPTH * eff_depth.max(0) + 25 * i32::from(tt_pv);
                if static_eval - margin >= beta {
                    return static_eval;
                }
            }

            // 2. Razoring: if static eval is far below alpha at low depth, drop into qsearch.
            if self.config.use_razoring
                && depth <= RAZOR_MAX_DEPTH
                && static_eval + RAZOR_MARGIN[usize::from(depth)] <= alpha
            {
                let q = self.quiescence(pos, ply, alpha, beta);
                if q <= alpha {
                    return q;
                }
            }

            // 3. Null Move Pruning with deep verification search (guarded against zugzwang).
            if self.config.use_nmp
                && allow_null
                && ply >= self.min_nmp_ply
                && excluded.is_none()
                && depth >= NMP_MIN_DEPTH
                && static_eval >= beta
                && pos.has_non_pawn_material(us)
            {
                let r = 3 + (depth / 4) + ((static_eval - beta) / 180).clamp(0, 3) as u8;
                let null_depth = depth.saturating_sub(1 + r);
                self.cont_keys[ply] = ContKey::NONE;
                self.push_nnue_null(ply);
                let undo = pos.make_null_move();
                let null_score = -self.pvs(
                    pos,
                    null_depth,
                    ply + 1,
                    -beta,
                    -beta + 1,
                    Move::NONE,
                    false,
                    !cut_node,
                );
                pos.unmake_null_move(undo);

                if self.aborted {
                    return 0;
                }
                if null_score >= beta && null_score < MATE_BOUND {
                    if depth < 12 || self.min_nmp_ply > 0 {
                        return beta;
                    }
                    let ver_depth = depth.saturating_sub(r);
                    self.min_nmp_ply = ply + (usize::from(ver_depth) * 3) / 4;
                    let ver_score =
                        self.pvs(pos, ver_depth, ply, beta - 1, beta, prev_move, false, false);
                    self.min_nmp_ply = 0;
                    if self.aborted {
                        return 0;
                    }
                    if ver_score >= beta {
                        return beta;
                    }
                }
            }

            // 3b. ProbCut: shallow verification of winning captures that exceed beta + margin.
            if self.config.use_probcut && excluded.is_none() && depth >= PROBCUT_MIN_DEPTH {
                let pc_margin = PROBCUT_MARGIN - 35 * i32::from(improving);
                let pc_beta = (beta + pc_margin).min(MATE_BOUND - 1);
                let pc_depth = depth - 4;
                let tt_blocks_pc = tt_depth >= pc_depth
                    && tt_score < pc_beta
                    && matches!(tt_bound, Some(Bound::Upper | Bound::Exact));
                if !tt_blocks_pc {
                    let mut pc_scratch = self.acquire_scratch();
                    let pc_ret = 'probcut: {
                        pos.generate_captures(&mut pc_scratch.moves);
                        score_qsearch_moves(
                            pos,
                            &pc_scratch.moves,
                            &mut pc_scratch.scores,
                            tt_move,
                            &self.heuristics,
                        );
                        let us_pc = pos.side_to_move();
                        let pc_see_thresh = (pc_beta - static_eval).max(1);
                        self.history_hashes.push(hash);

                        for idx in 0..pc_scratch.moves.len() {
                            let (mv, _) = pick_next(
                                pc_scratch.moves.as_mut_slice(),
                                &mut pc_scratch.scores,
                                idx,
                            );
                            if !see_ge(pos, mv, pc_see_thresh) {
                                continue;
                            }
                            let attacker = pos.piece_on(mv.from()).map_or(Piece::Pawn, |(_, p)| p);
                            let moved_piece = mv.promotion().unwrap_or(attacker);
                            let cap_piece = if mv.is_capture() && !mv.is_en_passant() {
                                pos.piece_on(mv.to()).map(|(_, p)| p)
                            } else {
                                None
                            };
                            let w_king = pos.king_square(Color::White);
                            let b_king = pos.king_square(Color::Black);
                            let undo = pos.make_move(mv);
                            self.record_nnue_move(
                                w_king, b_king, us_pc, attacker, mv, cap_piece, ply,
                            );
                            self.cont_keys[ply] = ContKey::new(us_pc, moved_piece, mv.to());
                            let mut pc_score =
                                -self.quiescence(pos, ply + 1, -pc_beta, -pc_beta + 1);
                            if pc_score >= pc_beta && !self.aborted {
                                pc_score = -self.pvs(
                                    pos,
                                    pc_depth,
                                    ply + 1,
                                    -pc_beta,
                                    -pc_beta + 1,
                                    mv,
                                    true,
                                    !cut_node,
                                );
                            }
                            pos.unmake_move(mv, undo);

                            if self.aborted {
                                self.history_hashes.pop();
                                break 'probcut Some(0);
                            }
                            if pc_score >= pc_beta {
                                self.history_hashes.pop();
                                if self.config.use_tt {
                                    self.tt.store(
                                        hash,
                                        ply,
                                        mv,
                                        pc_score,
                                        Some(raw_eval),
                                        pc_depth + 1,
                                        Bound::Lower,
                                        tt_pv,
                                    );
                                }
                                break 'probcut Some(pc_score);
                            }
                        }
                        self.history_hashes.pop();
                        None
                    };
                    self.scratch_pool.push(pc_scratch);
                    if let Some(score) = pc_ret {
                        return score;
                    }
                }
            }
        }

        // 4. Internal Iterative Reductions (IIR): reduce unordered high-depth non-check nodes.
        if self.config.use_iir
            && !in_check
            && excluded.is_none()
            && depth >= IIR_MIN_DEPTH
            && tt_move.is_none()
        {
            depth -= 1;
        }

        let prev4 = if ply >= 4 {
            self.cont_keys[ply - 4]
        } else {
            ContKey::NONE
        };
        let cont = [prev1, prev2, prev4];

        let killers = self.heuristics.killers(ply);
        let counter = self.heuristics.countermove(prev_move);
        let mut picker = MovePicker::new(tt_move, excluded, killers, counter, cont);
        let mut best_score = -INFINITY;
        let mut best_move = Move::NONE;
        let mut quiet_count = 0usize;
        let mut capture_count = 0usize;

        let mut scratch = self.acquire_scratch();
        self.history_hashes.push(hash);
        let mut move_index = 0usize;
        let mut check_info: Option<crate::board::CheckInfo> = None;

        let early_ret = 'moves: {
            while let Some(picked) = picker.next(pos, &self.heuristics, &mut scratch) {
                let mv = picked.mv;
                let i = move_index;
                move_index += 1;
                let is_quiet = !mv.is_capture() && !mv.is_promotion();
                let is_killer_or_counter = mv == killers[0] || mv == killers[1] || mv == counter;
                let attacker = pos.piece_on(mv.from()).map_or(Piece::Pawn, |(_, p)| p);
                let quiet_hist = if is_quiet {
                    picked.quiet_hist.unwrap_or_else(|| {
                        let threats = picker.threats(pos);
                        self.heuristics
                            .combined_quiet_score(us, pawn_hash, mv, attacker, threats, cont)
                    })
                } else {
                    0
                };

                let can_prune_candidate =
                    !is_root && !is_pv && !in_check && best_score > -MATE_BOUND;
                let mut prune_if_not_check = false;
                if can_prune_candidate {
                    if is_quiet {
                        let base_lmr = if self.config.use_lmr && depth >= 3 && i >= 2 {
                            lmr_reduction(depth, i + 1)
                        } else {
                            0
                        };
                        let lmr_depth = (i32::from(depth) - base_lmr).max(0);
                        // 5. Late Move Pruning (LMP).
                        if self.config.use_lmp
                            && depth <= LMP_MAX_DEPTH
                            && quiet_count >= lmp_threshold(depth, improving)
                        {
                            picker.skip_quiets();
                            prune_if_not_check = true;
                        }
                        // 6. LMR-depth Futility Pruning.
                        if self.config.use_futility
                            && lmr_depth <= i32::from(FUTILITY_MAX_DEPTH)
                            && static_eval + FUTILITY_BASE + FUTILITY_PER_DEPTH * lmr_depth <= alpha
                        {
                            prune_if_not_check = true;
                        }
                        // 6b. LMR-depth History leaf pruning for deeply negative quiet moves.
                        if !prune_if_not_check
                            && !is_killer_or_counter
                            && lmr_depth <= i32::from(HISTORY_PRUNE_MAX_DEPTH)
                            && quiet_count > 0
                            && quiet_hist < HISTORY_PRUNE_MARGIN * lmr_depth.max(1)
                        {
                            prune_if_not_check = true;
                        }
                        // 7a. LMR-depth SEE quiet pruning (drops moves that immediately hang pieces).
                        if !prune_if_not_check
                            && self.config.use_see_pruning
                            && lmr_depth <= i32::from(SEE_PRUNE_MAX_DEPTH)
                        {
                            let see_d = lmr_depth.max(1);
                            if !see_ge(pos, mv, -SEE_QUIET_MARGIN_SQ * see_d * see_d) {
                                prune_if_not_check = true;
                            }
                        }
                    } else if self.config.use_see_pruning
                        && mv.is_capture()
                        && !mv.is_promotion()
                        && depth <= SEE_PRUNE_MAX_DEPTH
                        && !see_ge(pos, mv, -SEE_CAPTURE_MARGIN_PER_DEPTH * i32::from(depth))
                    {
                        // 7b. Main-search SEE capture pruning.
                        prune_if_not_check = true;
                    }
                }

                let victim = if mv.is_en_passant() {
                    Some(Piece::Pawn)
                } else if mv.is_capture() {
                    pos.piece_on(mv.to()).map(|(_, p)| p)
                } else {
                    None
                };

                // 7c. Singular Extensions + Multi-Cut on promising TT moves (double/triple capped per line).
                let mut extension = 0i8;
                let parent_dse = if ply > 0 { self.se_counts[ply - 1] } else { 0 };
                if self.config.use_singular_ext
                    && !is_root
                    && !in_check
                    && depth >= SINGULAR_MIN_DEPTH
                    && mv == tt_move
                    && excluded.is_none()
                    && tt_depth >= depth - 3
                    && matches!(tt_bound, Some(Bound::Lower | Bound::Exact))
                    && tt_score.abs() < MATE_BOUND
                    && ply < MAX_PLY - 8
                {
                    let singular_beta = (tt_score - SINGULAR_MARGIN_PER_DEPTH * i32::from(depth))
                        .max(-MATE_BOUND + 1);
                    let singular_depth = (depth - 1) / 2;
                    self.history_hashes.pop();
                    self.excluded_moves[ply] = mv;
                    let singular_score = self.pvs(
                        pos,
                        singular_depth,
                        ply,
                        singular_beta - 1,
                        singular_beta,
                        prev_move,
                        false,
                        cut_node,
                    );
                    self.excluded_moves[ply] = Move::NONE;
                    self.history_hashes.push(hash);

                    if self.aborted {
                        self.history_hashes.pop();
                        break 'moves Some(0);
                    }
                    if singular_score < singular_beta {
                        extension = 1;
                        if !is_pv && parent_dse < 6 && singular_score < singular_beta - 25 {
                            extension = 2;
                            if is_quiet && singular_score < singular_beta - 120 {
                                extension = 3;
                            }
                        }
                    } else if singular_beta >= beta {
                        // Multi-Cut: at least one alternative move already beats beta.
                        self.history_hashes.pop();
                        break 'moves Some(singular_beta);
                    } else if tt_score >= beta || cut_node {
                        extension = -2;
                    } else if tt_score <= alpha {
                        extension = -1;
                    }
                }
                self.se_counts[ply] = parent_dse + u8::from(extension >= 2);

                if prune_if_not_check {
                    let ci = check_info.get_or_insert_with(|| pos.check_info());
                    if !pos.gives_check_fast(mv, attacker, ci) {
                        continue;
                    }
                }

                let w_king = pos.king_square(Color::White);
                let b_king = pos.king_square(Color::Black);
                let undo = pos.make_move(mv);
                let gives_check = pos.in_check();
                self.record_nnue_move(w_king, b_king, us, attacker, mv, victim, ply);
                let moved_piece = mv.promotion().unwrap_or(attacker);
                self.cont_keys[ply] = ContKey::new(us, moved_piece, mv.to());
                let new_depth = (i32::from(depth) - 1 + i32::from(extension))
                    .clamp(0, (MAX_PLY - 2) as i32) as u8;
                let nodes_before = self.nodes;

                let score = if !self.config.use_pvs || i == 0 {
                    -self.pvs(
                        pos,
                        new_depth,
                        ply + 1,
                        -beta,
                        -alpha,
                        mv,
                        true,
                        if is_pv && i == 0 { false } else { !cut_node },
                    )
                } else {
                    // 8. Late Move Reductions (LMR) for quiet moves and late non-PV captures.
                    let mut reduction = 0i32;
                    let lmr_min_move = if is_pv { 3 } else { 2 };
                    if self.config.use_lmr
                        && depth >= 3
                        && i >= lmr_min_move
                        && !in_check
                        && !gives_check
                    {
                        if is_quiet {
                            reduction = lmr_reduction(depth, i + 1);
                            if tt_pv {
                                reduction -= 1;
                            }
                            if !is_pv && !improving {
                                reduction += 1;
                            }
                            if cut_node {
                                reduction += 1 + i32::from(!tt_pv);
                            }
                            if !tt_move.is_none()
                                && (tt_move.is_capture() || tt_move.is_promotion())
                            {
                                reduction += 1;
                            }
                            if is_killer_or_counter {
                                reduction -= 1;
                            }
                            reduction -= quiet_hist / 8192;
                            reduction = reduction.clamp(0, i32::from(new_depth.saturating_sub(1)));
                        } else if !is_pv && mv.is_capture() && !mv.is_promotion() {
                            let cap_hist = victim
                                .map_or(0, |v| self.heuristics.capture_score(attacker, mv.to(), v));
                            reduction = lmr_reduction(depth, i + 1) / 2;
                            if tt_pv {
                                reduction -= 1;
                            }
                            if cut_node {
                                reduction += 1 + i32::from(!tt_pv);
                            }
                            reduction -= cap_hist / 8192;
                            reduction = reduction.clamp(0, i32::from(new_depth.saturating_sub(1)));
                        }
                    }

                    let reduced_depth = new_depth - reduction as u8;
                    let mut s = -self.pvs(
                        pos,
                        reduced_depth,
                        ply + 1,
                        -alpha - 1,
                        -alpha,
                        mv,
                        true,
                        true,
                    );
                    if s > alpha && reduction > 0 && !self.aborted {
                        s = -self.pvs(
                            pos,
                            new_depth,
                            ply + 1,
                            -alpha - 1,
                            -alpha,
                            mv,
                            true,
                            !cut_node,
                        );
                    }
                    if s > alpha && s < beta && !self.aborted {
                        s = -self.pvs(pos, new_depth, ply + 1, -beta, -alpha, mv, true, false);
                    }
                    s
                };
                pos.unmake_move(mv, undo);
                if is_root {
                    let idx = (mv.from().index() << 6) | mv.to().index();
                    self.root_nodes[idx] += self.nodes - nodes_before;
                }

                if self.aborted {
                    self.history_hashes.pop();
                    break 'moves Some(0);
                }

                if score > best_score {
                    best_score = score;
                    best_move = mv;
                    if score > alpha {
                        alpha = score;
                        self.pv.update(ply, mv);
                        if alpha >= beta {
                            let bonus_depth =
                                depth + u8::from(!in_check && static_eval <= orig_alpha);
                            let bonus = history_bonus(bonus_depth);
                            if is_quiet {
                                let threats = picker.threats(pos);
                                self.heuristics.record_killer(ply, mv);
                                self.heuristics.record_countermove(prev_move, mv);
                                self.heuristics.update_quiet_all(
                                    us, pawn_hash, mv, attacker, threats, cont, bonus,
                                );
                                for &(failed_q, failed_p) in &scratch.quiets_tried[..quiet_count] {
                                    self.heuristics.update_quiet_all(
                                        us, pawn_hash, failed_q, failed_p, threats, cont, -bonus,
                                    );
                                }
                            } else if let Some(v) = victim {
                                self.heuristics.update_capture(attacker, mv.to(), v, bonus);
                            }
                            for &(fa, ft, fv) in &scratch.captures_tried[..capture_count] {
                                self.heuristics.update_capture(fa, ft, fv, -bonus);
                            }
                            break;
                        }
                    }
                }

                if is_quiet {
                    if quiet_count < MAX_MOVES {
                        scratch.quiets_tried[quiet_count] = (mv, attacker);
                        quiet_count += 1;
                    }
                } else if let Some(v) = victim
                    && capture_count < MAX_MOVES
                {
                    scratch.captures_tried[capture_count] = (attacker, mv.to(), v);
                    capture_count += 1;
                }
            }
            None
        };
        self.scratch_pool.push(scratch);
        if let Some(score) = early_ret {
            return score;
        }

        self.history_hashes.pop();

        if move_index == 0 && excluded.is_none() {
            return if in_check {
                -MATE_SCORE + ply as i32
            } else {
                0
            };
        }

        if self.config.use_tt && excluded.is_none() && !self.aborted {
            let bound = if best_score <= orig_alpha {
                Bound::Upper
            } else if best_score >= beta {
                Bound::Lower
            } else {
                Bound::Exact
            };
            // Update pawn-structure static-eval correction history on quiet / non-tactical nodes.
            let best_is_quiet =
                best_move.is_none() || (!best_move.is_capture() && !best_move.is_promotion());
            if !in_check
                && best_is_quiet
                && best_score.abs() < MATE_BOUND
                && (bound == Bound::Exact
                    || (bound == Bound::Lower && best_score > corrected_eval)
                    || (bound == Bound::Upper && best_score < corrected_eval))
            {
                self.heuristics.update_correction(
                    us,
                    corr_keys,
                    depth,
                    best_score - corrected_eval,
                );
            }
            let stored_eval = if in_check { None } else { Some(raw_eval) };
            self.tt.store(
                hash,
                ply,
                best_move,
                best_score,
                stored_eval,
                depth,
                bound,
                tt_pv,
            );
        }

        best_score
    }

    fn quiescence(&mut self, pos: &mut Position, ply: usize, mut alpha: i32, beta: i32) -> i32 {
        if self.check_abort() {
            return 0;
        }
        self.nodes += 1;

        if ply >= MAX_PLY - 1 {
            return self.eval_pos(pos, ply);
        }

        let in_check = pos.in_check();
        let hash = pos.hash();
        let mut tt_move = Move::NONE;
        let mut tt_eval = None;
        let mut tt_hit_score = None;
        let mut tt_pv = beta - alpha > 1;
        if self.config.use_tt
            && let Some(hit) = self.tt.probe(hash, ply)
        {
            tt_move = hit.best_move;
            tt_eval = hit.static_eval;
            tt_pv |= hit.tt_pv;
            if hit.score.abs() < MATE_BOUND {
                tt_hit_score = Some((hit.score, hit.bound));
            }
            match hit.bound {
                Bound::Exact => return hit.score,
                Bound::Lower if hit.score >= beta => return hit.score,
                Bound::Upper if hit.score <= alpha => return hit.score,
                _ => {}
            }
        }

        let mut best_score = -INFINITY;
        let mut best_move = Move::NONE;
        let mut raw_sp_eval = None;
        let stand_pat = if !in_check {
            let raw_sp = tt_eval.unwrap_or_else(|| self.eval_pos_leaf(pos, ply));
            raw_sp_eval = Some(raw_sp);
            let q_corr_keys = CorrKeys {
                pawn: pos.pawn_hash(),
                non_pawn: [
                    pos.non_pawn_hash(crate::board::types::Color::White),
                    pos.non_pawn_hash(crate::board::types::Color::Black),
                ],
                minor: pos.minor_hash(),
                major: pos.major_hash(),
                prev1: if ply >= 1 {
                    self.cont_keys[ply - 1]
                } else {
                    ContKey::NONE
                },
                prev2: if ply >= 2 {
                    self.cont_keys[ply - 2]
                } else {
                    ContKey::NONE
                },
            };
            let mut sp = (raw_sp
                + self
                    .heuristics
                    .eval_correction(pos.side_to_move(), q_corr_keys))
            .clamp(-MATE_BOUND + 1, MATE_BOUND - 1);
            if let Some((score, bound)) = tt_hit_score {
                match bound {
                    Bound::Exact => sp = score,
                    Bound::Lower if score > sp => sp = score,
                    Bound::Upper if score < sp => sp = score,
                    _ => {}
                }
            }
            if sp >= beta {
                return sp;
            }
            if sp > alpha {
                alpha = sp;
            }
            best_score = sp;
            sp
        } else {
            -INFINITY
        };

        let mut scratch = self.acquire_scratch();
        let q_result = 'qmoves: {
            if in_check {
                pos.generate_legal(&mut scratch.moves);
                if scratch.moves.is_empty() {
                    break 'qmoves -MATE_SCORE + ply as i32;
                }
                let q_prev1 = if ply >= 1 {
                    self.cont_keys[ply - 1]
                } else {
                    ContKey::NONE
                };
                score_qsearch_evasions(
                    pos,
                    &scratch.moves,
                    &mut scratch.scores,
                    tt_move,
                    q_prev1,
                    &self.heuristics,
                );
            } else {
                pos.generate_captures(&mut scratch.moves);
                score_qsearch_moves(
                    pos,
                    &scratch.moves,
                    &mut scratch.scores,
                    tt_move,
                    &self.heuristics,
                );
            }

            let us = pos.side_to_move();
            let count = scratch.moves.len();
            let mut quiet_evasions = 0usize;
            let mut q_cap_count = 0usize;
            for i in 0..count {
                let (mv, _) = pick_next(scratch.moves.as_mut_slice(), &mut scratch.scores, i);

                if !in_check {
                    if self.config.use_delta_pruning && !mv.is_promotion() {
                        let victim_val = if mv.is_en_passant() {
                            SEE_VALUE[Piece::Pawn.index()]
                        } else {
                            pos.piece_on(mv.to())
                                .map_or(0, |(_, p)| SEE_VALUE[p.index()])
                        };
                        if stand_pat + victim_val + 200 < alpha {
                            continue;
                        }
                    }
                    if self.config.use_see_qsearch && mv.is_capture() && !see_ge(pos, mv, 0) {
                        continue;
                    }
                } else if best_score > -MATE_BOUND {
                    if !mv.is_capture() && !mv.is_promotion() {
                        quiet_evasions += 1;
                        if quiet_evasions > 2 {
                            continue;
                        }
                    } else if self.config.use_see_qsearch
                        && mv.is_capture()
                        && !mv.is_promotion()
                        && !see_ge(pos, mv, 0)
                    {
                        continue;
                    }
                }

                let attacker = pos.piece_on(mv.from()).map_or(Piece::Pawn, |(_, p)| p);
                let moved_piece = mv.promotion().unwrap_or(attacker);
                let cap_piece = if mv.is_capture() && !mv.is_en_passant() {
                    pos.piece_on(mv.to()).map(|(_, p)| p)
                } else {
                    None
                };
                let victim = if mv.is_en_passant() {
                    Some(Piece::Pawn)
                } else {
                    cap_piece
                };
                let w_king = pos.king_square(Color::White);
                let b_king = pos.king_square(Color::Black);
                let undo = pos.make_move(mv);
                self.record_nnue_move(w_king, b_king, us, attacker, mv, cap_piece, ply);
                self.cont_keys[ply] = ContKey::new(us, moved_piece, mv.to());
                let score = -self.quiescence(pos, ply + 1, -beta, -alpha);
                pos.unmake_move(mv, undo);

                if self.aborted {
                    break 'qmoves 0;
                }

                if score > best_score {
                    best_score = score;
                    if score > alpha {
                        alpha = score;
                        best_move = mv;
                        if alpha >= beta {
                            if let Some(v) = victim {
                                const Q_CAP_BONUS: i32 = 128;
                                self.heuristics
                                    .update_capture(attacker, mv.to(), v, Q_CAP_BONUS);
                                for &(fa, ft, fv) in &scratch.captures_tried[..q_cap_count] {
                                    self.heuristics.update_capture(fa, ft, fv, -Q_CAP_BONUS);
                                }
                            }
                            break;
                        }
                    }
                }

                if let Some(v) = victim
                    && q_cap_count < MAX_MOVES
                {
                    scratch.captures_tried[q_cap_count] = (attacker, mv.to(), v);
                    q_cap_count += 1;
                }
            }
            best_score
        };
        self.scratch_pool.push(scratch);
        if self.config.use_tt && !self.aborted && q_result.abs() < MATE_BOUND {
            let bound = if q_result >= beta {
                Bound::Lower
            } else {
                Bound::Upper
            };
            self.tt
                .store(hash, ply, best_move, q_result, raw_sp_eval, 0, bound, tt_pv);
        }
        q_result
    }
}

/// Dynamic soft time scaling based on best-move stability, score drops, and root node share.
#[inline]
fn adjusted_soft_limit(
    base_soft_ms: u64,
    hard_ms: Option<u64>,
    depth: u8,
    stability: u8,
    score_drop_cp: i32,
    best_move_node_frac: Option<f64>,
) -> u64 {
    if depth < 4 {
        return base_soft_ms;
    }
    let mut factor = match stability {
        0 => 1.35,
        1 => 1.15,
        2..=3 => 1.00,
        4..=5 => 0.85,
        _ => 0.70,
    };
    if score_drop_cp >= 40 {
        factor *= 1.30;
    } else if score_drop_cp >= 20 {
        factor *= 1.15;
    }
    if depth >= 5
        && let Some(frac) = best_move_node_frac
    {
        // Clock-neutral node-TM: spend less time on easy moves (high best-move node share)
        // and invest deeper on contested tactical positions (low best-move node share).
        let node_factor = (1.55 - frac).clamp(0.55, 1.45);
        factor *= node_factor;
    }
    let scaled = ((base_soft_ms as f64) * factor).round() as u64;
    scaled.clamp(1, hard_ms.unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::pesto::PestoEvaluator;

    #[test]
    fn formats_cp_and_mate_scores() {
        assert_eq!(format_uci_score(125), "cp 125");
        assert_eq!(format_uci_score(-42), "cp -42");
        assert_eq!(format_uci_score(MATE_SCORE - 1), "mate 1");
        assert_eq!(format_uci_score(MATE_SCORE - 3), "mate 2");
        assert_eq!(format_uci_score(-(MATE_SCORE - 2)), "mate -1");
        assert_eq!(format_uci_score(-(MATE_SCORE - 4)), "mate -2");

        let (w0, d0, l0) = format_uci_wdl(0);
        assert_eq!(w0, l0);
        assert_eq!(w0 + d0 + l0, 1000);
        assert!(d0 > 800);
        let (wp, dp, lp) = format_uci_wdl(175);
        let (wn, dn, ln) = format_uci_wdl(-175);
        assert_eq!((wp, dp, lp), (ln, dn, wn));
        assert_eq!(wp + dp + lp, 1000);
        assert!((495..=505).contains(&wp));
        assert_eq!(format_uci_wdl(MATE_SCORE - 1), (1000, 0, 0));
        assert_eq!(format_uci_wdl(-(MATE_SCORE - 1)), (0, 0, 1000));

        let ps = PonderState::default();
        assert!(ps.is_pondering());
        ps.hit();
        assert!(!ps.is_pondering());
        assert!(ps.effective_elapsed_ms(Instant::now()) <= 5);
    }

    fn noop_info(_: &IterationInfo) {}

    #[test]
    fn finds_mate_in_one_with_full_selectivity() {
        let mut pos = Position::from_fen(
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        )
        .unwrap();
        let tt = TranspositionTable::with_entries(1024);
        let mut searcher =
            Searcher::new(&PestoEvaluator, &tt, Arc::new(AtomicBool::new(false)), &[]);
        let res = searcher.search(
            &mut pos,
            SearchLimits {
                max_depth: Some(5),
                ..Default::default()
            },
            noop_info,
        );
        assert_eq!(res.best_move.to_uci(), "h5f7");
        assert!(res.score >= MATE_BOUND);
    }

    #[test]
    fn handles_terminal_positions_gracefully() {
        let tt = TranspositionTable::with_entries(256);
        let stop = Arc::new(AtomicBool::new(false));
        let mut mate = Position::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        let mut searcher = Searcher::new(&PestoEvaluator, &tt, stop.clone(), &[]);
        let res = searcher.search(
            &mut mate,
            SearchLimits {
                max_depth: Some(2),
                ..Default::default()
            },
            noop_info,
        );
        assert!(res.best_move.is_none());
        assert_eq!(res.score, -MATE_SCORE);

        let mut stale = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        let mut searcher2 = Searcher::new(&PestoEvaluator, &tt, stop, &[]);
        let res2 = searcher2.search(
            &mut stale,
            SearchLimits {
                max_depth: Some(2),
                ..Default::default()
            },
            noop_info,
        );
        assert!(res2.best_move.is_none());
        assert_eq!(res2.score, 0);
    }

    #[test]
    fn respects_external_stop_flag_and_configs() {
        let _ = SearchConfig::m2_baseline();
        let _ = SearchConfig::m3_baseline();
        let mut pos = Position::startpos();
        let tt = TranspositionTable::with_entries(256);
        let stop = Arc::new(AtomicBool::new(true));
        let mut searcher = Searcher::new(&PestoEvaluator, &tt, stop, &[]);
        let res = searcher.search(
            &mut pos,
            SearchLimits {
                max_depth: Some(6),
                ..Default::default()
            },
            |_| {},
        );
        assert!(!res.best_move.is_none());
        assert!(res.depth <= 1);
    }

    #[test]
    fn adjusted_soft_limit_covers_all_stability_and_drop_branches() {
        assert_eq!(adjusted_soft_limit(1000, Some(3000), 3, 0, 50, None), 1000);
        assert!(adjusted_soft_limit(1000, Some(3000), 6, 0, 0, None) > 1000);
        assert!(adjusted_soft_limit(1000, Some(3000), 6, 1, 0, None) > 1000);
        assert_eq!(adjusted_soft_limit(1000, Some(3000), 6, 2, 0, None), 1000);
        assert!(adjusted_soft_limit(1000, Some(3000), 6, 4, 0, None) < 1000);
        assert!(adjusted_soft_limit(1000, Some(3000), 6, 6, 0, None) < 800);
        assert!(adjusted_soft_limit(1000, Some(3000), 6, 2, 25, None) > 1000);
        assert!(
            adjusted_soft_limit(1000, Some(3000), 6, 2, 50, None)
                > adjusted_soft_limit(1000, Some(3000), 6, 2, 25, None)
        );
        assert_eq!(adjusted_soft_limit(1000, Some(1200), 6, 0, 60, None), 1200);
        // Node-TM reduces time when best move dominates nodes, extends when contested.
        assert!(adjusted_soft_limit(1000, Some(3000), 6, 2, 0, Some(0.95)) < 700);
        assert!(adjusted_soft_limit(1000, Some(3000), 6, 2, 0, Some(0.20)) > 1300);
    }

    #[test]
    fn formats_wdl_and_ponder_state_basics() {
        assert_eq!(format_uci_wdl(20_000), (1000, 0, 0));
        assert_eq!(format_uci_wdl(-20_000), (0, 0, 1000));
        let (w0, d0, l0) = format_uci_wdl(0);
        assert_eq!(w0, l0);
        assert_eq!(w0 + d0 + l0, 1000);
        assert!(d0 > 800);
        let (wp, dp, lp) = format_uci_wdl(175);
        let (wn, dn, ln) = format_uci_wdl(-175);
        assert_eq!(wp + dp + lp, 1000);
        assert_eq!((wp, dp, lp), (ln, dn, wn));

        let ps = Arc::new(PonderState::default());
        assert!(ps.is_pondering());
        let ps_bg = Arc::clone(&ps);
        let hitter = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(8));
            ps_bg.hit();
        });
        let mut pos = Position::startpos();
        let tt = TranspositionTable::with_entries(256);
        let stop = Arc::new(AtomicBool::new(false));
        let mut s = Searcher::new(&PestoEvaluator, &tt, stop, &[]);
        let res = s.search(
            &mut pos,
            SearchLimits {
                max_depth: Some(1),
                ponder: Some(Arc::clone(&ps)),
                ..Default::default()
            },
            noop_info,
        );
        hitter.join().unwrap();
        assert!(!ps.is_pondering());
        assert!(!res.best_move.is_none());
        assert!(ps.effective_elapsed_ms(Instant::now()) <= 100);

        // Exercise deep NMP verification search (depth >= 12) on a fast rook endgame.
        let mut eg = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1").unwrap();
        let mut s_eg = Searcher::new(&PestoEvaluator, &tt, Arc::new(AtomicBool::new(false)), &[]);
        let eg_res = s_eg.search(
            &mut eg,
            SearchLimits {
                max_depth: Some(13),
                ..Default::default()
            },
            noop_info,
        );
        assert!(!eg_res.best_move.is_none());
    }

    #[test]
    fn repetition_distinguishes_twofold_in_search_and_threefold_in_game() {
        let pos =
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 8 5").unwrap();
        let h = pos.hash();
        let tt = TranspositionTable::with_entries(64);
        let stop = Arc::new(AtomicBool::new(false));

        // 1 prior occurrence in pre-root game history -> NOT yet a 3-fold draw.
        let s1 = Searcher::new(&PestoEvaluator, &tt, stop.clone(), &[h, 0x1111]);
        assert!(!s1.is_repetition(&pos));

        // 2 prior occurrences in pre-root game history -> 3-fold draw.
        let s2 = Searcher::new(&PestoEvaluator, &tt, stop.clone(), &[h, 0x1111, h, 0x2222]);
        assert!(s2.is_repetition(&pos));

        // 1 occurrence inside the search tree (at/after game_history_len) -> 2-fold draw.
        let mut s3 = Searcher::new(&PestoEvaluator, &tt, stop, &[]);
        s3.history_hashes.push(h);
        s3.history_hashes.push(0x3333);
        assert!(s3.is_repetition(&pos));
    }

    #[test]
    fn incremental_nnue_search_and_edge_branches() {
        use crate::eval::hce::HceEvaluator;
        use crate::eval::nnue::NnueEvaluator;

        let nnue = NnueEvaluator::default();
        let hce = HceEvaluator::default();
        let tt = TranspositionTable::with_entries(4096);
        let stop = Arc::new(AtomicBool::new(false));
        let mut pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();

        // Exercise incremental NNUE search, aspiration re-search, ProbCut, and history pruning.
        let mut searcher = Searcher::new(&nnue, &tt, stop.clone(), &[]);
        let res = searcher.search(
            &mut pos,
            SearchLimits {
                max_depth: Some(7),
                ..Default::default()
            },
            noop_info,
        );
        assert!(!res.best_move.is_none());
        assert_eq!(res.depth, 7);

        // Exercise MAX_PLY boundary guards in PvTable, pvs, and quiescence.
        let mut pv = PvTable::new();
        pv.update(MAX_PLY - 1, res.best_move);
        let _ = searcher.pvs(
            &mut pos,
            1,
            MAX_PLY - 1,
            -INFINITY,
            INFINITY,
            Move::NONE,
            false,
            false,
        );
        let _ = searcher.quiescence(&mut pos, MAX_PLY - 1, -INFINITY, INFINITY);

        // Exercise ProbCut with use_tt = false (covers non-TT ProbCut & hashfull = 0).
        let no_tt_cfg = SearchConfig {
            use_tt: false,
            ..Default::default()
        };
        let mut s_nott = Searcher::with_config(&nnue, &tt, no_tt_cfg, stop.clone(), &[]);
        let res_nott = s_nott.search(
            &mut pos,
            SearchLimits {
                max_depth: Some(5),
                ..Default::default()
            },
            noop_info,
        );
        assert!(!res_nott.best_move.is_none());

        // Exercise node-limit abort, hard-time abort, stop-between-iterations, and mate stop.
        let mut s_nodes = Searcher::new(&nnue, &tt, stop.clone(), &[]);
        let res_nodes = s_nodes.search(
            &mut pos,
            SearchLimits {
                max_nodes: Some(500),
                ..Default::default()
            },
            noop_info,
        );
        assert!(!res_nodes.best_move.is_none());

        let mut s_hard = Searcher::new(&nnue, &tt, stop.clone(), &[]);
        let res_hard = s_hard.search(
            &mut pos,
            SearchLimits {
                hard_time_ms: Some(2),
                ..Default::default()
            },
            noop_info,
        );
        assert!(!res_hard.best_move.is_none());

        let stop_after_d1 = Arc::new(AtomicBool::new(false));
        let flag_ref = Arc::clone(&stop_after_d1);
        let mut s_stop = Searcher::new(&nnue, &tt, stop_after_d1, &[]);
        let _ = s_stop.search(
            &mut pos,
            SearchLimits {
                max_depth: Some(5),
                ..Default::default()
            },
            move |info| {
                if info.depth >= 1 {
                    flag_ref.store(true, Ordering::Relaxed);
                }
            },
        );

        // Exercise terminal root, mate-on-move-50, and check-on-move-50 for both NNUE and HCE.
        let mut mate_root = Position::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        let mut s_mate_root = Searcher::new(&nnue, &tt, stop.clone(), &[]);
        assert!(
            s_mate_root
                .search(
                    &mut mate_root,
                    SearchLimits {
                        max_depth: Some(2),
                        ..Default::default()
                    },
                    noop_info,
                )
                .best_move
                .is_none()
        );

        for fen in [
            "7k/5Q2/6K1/8/8/8/8/8 w - - 99 60",
            "8/8/4k3/8/8/4K3/4R3/8 w - - 99 80",
        ] {
            let mut p_nnue = Position::from_fen(fen).unwrap();
            let mut sn = Searcher::new(&nnue, &tt, stop.clone(), &[]);
            let _ = sn.search(
                &mut p_nnue,
                SearchLimits {
                    max_depth: Some(4),
                    ..Default::default()
                },
                noop_info,
            );
            let mut p_hce = Position::from_fen(fen).unwrap();
            let mut sh = Searcher::new(&hce, &tt, stop.clone(), &[]);
            let _ = sh.search(
                &mut p_hce,
                SearchLimits {
                    max_depth: Some(4),
                    ..Default::default()
                },
                noop_info,
            );
        }

        // Exercise max_depth = None mate early exit on NNUE.
        let mut m1 = Position::from_fen(
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        )
        .unwrap();
        let mut s_m1 = Searcher::new(&nnue, &tt, stop, &[]);
        let res_m1 = s_m1.search(
            &mut m1,
            SearchLimits {
                soft_time_ms: Some(500),
                hard_time_ms: Some(1000),
                ..Default::default()
            },
            noop_info,
        );
        assert!(res_m1.score >= MATE_BOUND);
    }

    #[test]
    fn dual_net_lazy_stack_matches_direct_evaluator_in_search() {
        use crate::eval::nnue::{
            INPUT_FEATURES, NnueEvaluator, NnueNetwork, OUTPUT_BUCKETS, SMALL_HIDDEN_SIZE,
            SmallNnueNetwork,
        };

        /// Wrapper that disables `as_nnue()` / `as_small_nnue()` so `Searcher` evaluates every
        /// node from scratch via `NnueEvaluator::evaluate(pos)`.
        struct DirectDualEval<'a>(&'a NnueEvaluator);
        impl Evaluator for DirectDualEval<'_> {
            fn evaluate(&self, pos: &Position) -> i32 {
                self.0.evaluate(pos)
            }
        }

        // Build a deterministic Small Net whose raw scores span both sides of threshold = 120 cp
        // across Kiwipete subtrees (exercising Small-only cutoffs, Big fallback catch-up across
        // multiple skipped plies, null-move aliasing, and king-bucket Finny refreshes).
        let mut ft_weights = vec![[0i16; SMALL_HIDDEN_SIZE]; INPUT_FEATURES];
        let ft_bias = [4i16; SMALL_HIDDEN_SIZE];
        for (idx, row) in ft_weights.iter_mut().enumerate() {
            let local = idx % crate::eval::nnue::BASE_FEATURES;
            let rel_color = local / 384;
            let piece_idx = (local % 384) / 64;
            let sq = (local % 64) as i16;
            let base = if rel_color == 0 {
                [8, 22, 24, 38, 70, 4][piece_idx]
            } else {
                0
            };
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = base + ((sq + j as i16) % 5);
            }
        }
        let mut out_weights = [[[0i16; SMALL_HIDDEN_SIZE]; 2]; OUTPUT_BUCKETS];
        for ow in &mut out_weights {
            for j in 0..SMALL_HIDDEN_SIZE {
                ow[0][j] = 10;
                ow[1][j] = -10;
            }
        }
        let small =
            SmallNnueNetwork::from_parts(ft_weights, ft_bias, out_weights, [0i16; OUTPUT_BUCKETS]);
        let dual = NnueEvaluator::with_small(NnueNetwork::default(), small, 120);
        let direct = DirectDualEval(&dual);

        let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
        let tt_lazy = TranspositionTable::with_mb(4);
        let tt_direct = TranspositionTable::with_mb(4);
        let stop = Arc::new(AtomicBool::new(false));
        let mut pos_lazy = Position::from_fen(fen).unwrap();
        let mut pos_direct = Position::from_fen(fen).unwrap();

        let mut s_lazy = Searcher::new(&dual, &tt_lazy, stop.clone(), &[]);
        let mut s_direct = Searcher::new(&direct, &tt_direct, stop, &[]);
        let limits = SearchLimits {
            max_depth: Some(6),
            ..Default::default()
        };
        let res_lazy = s_lazy.search(&mut pos_lazy, limits.clone(), noop_info);
        let res_direct = s_direct.search(&mut pos_direct, limits, noop_info);
        assert_eq!(res_lazy.best_move, res_direct.best_move);
        assert_eq!(res_lazy.score, res_direct.score);
        assert_eq!(res_lazy.nodes, res_direct.nodes);
        assert_eq!(res_lazy.pv, res_direct.pv);
    }
}
