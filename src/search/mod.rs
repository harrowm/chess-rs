//! Principal Variation Search (PVS), aspiration windows, quiescence search, transposition table,
//! Static Exchange Evaluation, and move ordering heuristics.

pub mod history;
pub mod ordering;
pub mod see;
pub mod tt;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::board::Position;
use crate::board::moves::{MAX_MOVES, Move, MoveList};
use crate::board::types::Piece;
use crate::eval::Evaluator;
use crate::search::history::{HistoryTables, history_bonus};
use crate::search::ordering::{pick_next, score_main_moves, score_qsearch_moves};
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
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            use_tt: true,
            use_pvs: true,
            use_aspiration: true,
            use_see_qsearch: true,
            use_delta_pruning: true,
        }
    }
}

impl SearchConfig {
    /// Minimal M2-style configuration (for A/B SPRT comparison against M3+).
    #[must_use]
    pub const fn m2_baseline() -> Self {
        Self {
            use_tt: false,
            use_pvs: false,
            use_aspiration: false,
            use_see_qsearch: false,
            use_delta_pruning: false,
        }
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

/// Stateful PVS + TT + SEE searcher.
pub struct Searcher<'a, E: Evaluator> {
    eval: &'a E,
    tt: &'a TranspositionTable,
    config: SearchConfig,
    stop: Arc<AtomicBool>,
    nodes: u64,
    aborted: bool,
    start_time: Instant,
    limits: SearchLimits,
    history_hashes: Vec<u64>,
    heuristics: HistoryTables,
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
        Self {
            eval,
            tt,
            config,
            stop,
            nodes: 0,
            aborted: false,
            start_time: Instant::now(),
            limits: SearchLimits::default(),
            history_hashes: game_history.to_vec(),
            heuristics: HistoryTables::new(),
            pv: PvTable::new(),
        }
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
        self.start_time = Instant::now();
        self.limits = limits;
        self.heuristics.age();
        if self.config.use_tt {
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
        let mut completed_depth = 0u8;
        let mut best_pv = vec![best_move];

        for depth in 1..=max_depth {
            if depth > 1 && self.stop.load(Ordering::Relaxed) {
                break;
            }

            let score = if self.config.use_aspiration && depth >= 4 && best_score.abs() < MATE_BOUND
            {
                self.aspiration_search(pos, depth, best_score)
            } else {
                self.pvs(pos, depth, 0, -INFINITY, INFINITY, Move::NONE)
            };

            if self.aborted && depth > 1 {
                break;
            }
            let pv = self.pv.root_pv();
            if let Some(&first) = pv.first() {
                best_move = first;
                best_pv = pv;
            }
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
            if let Some(soft) = self.limits.soft_time_ms
                && self.start_time.elapsed().as_millis() as u64 >= soft
            {
                break;
            }
            if self.limits.max_depth.is_none() && best_score.abs() >= MATE_BOUND {
                break;
            }
        }

        SearchResult {
            best_move,
            score: best_score,
            depth: completed_depth,
            nodes: self.nodes,
            pv: best_pv,
        }
    }

    /// Searches with progressively widening aspiration windows around `prev_score`.
    fn aspiration_search(&mut self, pos: &mut Position, depth: u8, prev_score: i32) -> i32 {
        let mut delta = 25i32;
        let mut alpha = (prev_score - delta).max(-INFINITY);
        let mut beta = (prev_score + delta).min(INFINITY);

        loop {
            let score = self.pvs(pos, depth, 0, alpha, beta, Move::NONE);
            if self.aborted {
                return score;
            }
            if score <= alpha {
                alpha = (alpha - delta).max(-INFINITY);
                beta = (alpha + beta) / 2;
            } else if score >= beta {
                beta = (beta + delta).min(INFINITY);
            } else {
                return score;
            }
            delta *= 2;
            if delta > 800 {
                alpha = -INFINITY;
                beta = INFINITY;
            }
        }
    }

    #[inline]
    fn check_abort(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if (self.nodes & STOP_CHECK_MASK) == 0 {
            if self.stop.load(Ordering::Relaxed) {
                self.aborted = true;
                return true;
            }
            if let Some(max_nodes) = self.limits.max_nodes
                && self.nodes >= max_nodes
            {
                self.aborted = true;
                return true;
            }
            if let Some(hard) = self.limits.hard_time_ms
                && self.start_time.elapsed().as_millis() as u64 >= hard
            {
                self.aborted = true;
                return true;
            }
        }
        false
    }

    #[inline]
    fn is_repetition(&self, pos: &Position) -> bool {
        let len = self.history_hashes.len();
        let lookback = (pos.halfmove_clock() as usize).min(len);
        let target = pos.hash();
        let mut step = 2usize;
        while step <= lookback {
            if self.history_hashes[len - step] == target {
                return true;
            }
            step += 2;
        }
        false
    }

    fn pvs(
        &mut self,
        pos: &mut Position,
        depth: u8,
        ply: usize,
        mut alpha: i32,
        mut beta: i32,
        prev_move: Move,
    ) -> i32 {
        self.pv.clear_ply(ply);

        if ply >= MAX_PLY - 1 {
            return self.eval.evaluate(pos);
        }

        let is_root = ply == 0;
        let is_pv = beta - alpha > 1;

        if !is_root
            && (pos.is_fifty_move_draw()
                || pos.is_insufficient_material()
                || self.is_repetition(pos))
        {
            return 0;
        }

        // Mate-distance pruning: no line at `ply` can beat mate-in-0 or lose worse than mated-in-0.
        if !is_root {
            alpha = alpha.max(-MATE_SCORE + ply as i32);
            beta = beta.min(MATE_SCORE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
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
        let mut tt_move = Move::NONE;

        if self.config.use_tt
            && let Some(hit) = self.tt.probe(hash, ply)
        {
            tt_move = hit.best_move;
            if !is_pv && hit.depth >= depth {
                match hit.bound {
                    Bound::Exact => return hit.score,
                    Bound::Lower if hit.score >= beta => return hit.score,
                    Bound::Upper if hit.score <= alpha => return hit.score,
                    _ => {}
                }
            }
        }

        let mut moves = MoveList::new();
        pos.generate_legal(&mut moves);
        if moves.is_empty() {
            return if pos.in_check() {
                -MATE_SCORE + ply as i32
            } else {
                0
            };
        }

        let mut scores = [0i32; MAX_MOVES];
        score_main_moves(
            pos,
            &moves,
            &mut scores,
            tt_move,
            ply,
            prev_move,
            &self.heuristics,
        );

        let us = pos.side_to_move();
        let mut best_score = -INFINITY;
        let mut best_move = Move::NONE;
        let mut quiets_tried = [Move::NONE; MAX_MOVES];
        let mut quiet_count = 0usize;

        self.history_hashes.push(hash);
        let count = moves.len();

        for i in 0..count {
            let (mv, _) = pick_next(moves.as_mut_slice(), &mut scores, i);
            let is_quiet = !mv.is_capture() && !mv.is_promotion();
            let attacker = pos.piece_on(mv.from()).map_or(Piece::Pawn, |(_, p)| p);
            let victim = if mv.is_en_passant() {
                Some(Piece::Pawn)
            } else if mv.is_capture() {
                pos.piece_on(mv.to()).map(|(_, p)| p)
            } else {
                None
            };

            let undo = pos.make_move(mv);
            let score = if !self.config.use_pvs || i == 0 {
                -self.pvs(pos, depth - 1, ply + 1, -beta, -alpha, mv)
            } else {
                let s = -self.pvs(pos, depth - 1, ply + 1, -alpha - 1, -alpha, mv);
                if s > alpha && s < beta && !self.aborted {
                    -self.pvs(pos, depth - 1, ply + 1, -beta, -alpha, mv)
                } else {
                    s
                }
            };
            pos.unmake_move(mv, undo);

            if self.aborted {
                self.history_hashes.pop();
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    self.pv.update(ply, mv);
                    if alpha >= beta {
                        let bonus = history_bonus(depth);
                        if is_quiet {
                            self.heuristics.record_killer(ply, mv);
                            self.heuristics.record_countermove(prev_move, mv);
                            self.heuristics.update_quiet(us, mv, bonus);
                            for &failed_q in &quiets_tried[..quiet_count] {
                                self.heuristics.update_quiet(us, failed_q, -bonus);
                            }
                        } else if let Some(v) = victim {
                            self.heuristics.update_capture(attacker, mv.to(), v, bonus);
                        }
                        break;
                    }
                }
            }

            if is_quiet && quiet_count < MAX_MOVES {
                quiets_tried[quiet_count] = mv;
                quiet_count += 1;
            }
        }

        self.history_hashes.pop();

        if self.config.use_tt && !self.aborted {
            let bound = if best_score <= orig_alpha {
                Bound::Upper
            } else if best_score >= beta {
                Bound::Lower
            } else {
                Bound::Exact
            };
            self.tt
                .store(hash, ply, best_move, best_score, None, depth, bound);
        }

        best_score
    }

    fn quiescence(&mut self, pos: &mut Position, ply: usize, mut alpha: i32, beta: i32) -> i32 {
        if self.check_abort() {
            return 0;
        }
        self.nodes += 1;

        if ply >= MAX_PLY - 1 {
            return self.eval.evaluate(pos);
        }

        let in_check = pos.in_check();
        let hash = pos.hash();
        let mut tt_move = Move::NONE;
        if self.config.use_tt
            && let Some(hit) = self.tt.probe(hash, ply)
        {
            tt_move = hit.best_move;
            match hit.bound {
                Bound::Exact => return hit.score,
                Bound::Lower if hit.score >= beta => return hit.score,
                Bound::Upper if hit.score <= alpha => return hit.score,
                _ => {}
            }
        }

        let mut best_score = -INFINITY;
        let stand_pat = if !in_check {
            let sp = self.eval.evaluate(pos);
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

        let mut moves = MoveList::new();
        if in_check {
            pos.generate_legal(&mut moves);
            if moves.is_empty() {
                return -MATE_SCORE + ply as i32;
            }
        } else {
            pos.generate_captures(&mut moves);
        }

        let mut scores = [0i32; MAX_MOVES];
        score_qsearch_moves(pos, &moves, &mut scores, tt_move);

        let count = moves.len();
        for i in 0..count {
            let (mv, _) = pick_next(moves.as_mut_slice(), &mut scores, i);

            if !in_check {
                // Delta pruning: skip captures that cannot raise stand-pat near alpha.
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
                // SEE pruning: skip losing captures in quiescence.
                if self.config.use_see_qsearch && mv.is_capture() && !see_ge(pos, mv, 0) {
                    continue;
                }
            }

            let undo = pos.make_move(mv);
            let score = -self.quiescence(pos, ply + 1, -beta, -alpha);
            pos.unmake_move(mv, undo);

            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }

        best_score
    }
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
    }

    #[test]
    fn finds_mate_in_one_with_tt_and_pvs() {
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
                max_depth: Some(4),
                ..Default::default()
            },
            |_| {},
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
            |_| {},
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
            |_| {},
        );
        assert!(res2.best_move.is_none());
        assert_eq!(res2.score, 0);
    }

    #[test]
    fn respects_external_stop_flag() {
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
}
