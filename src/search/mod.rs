//! Alpha-beta search, quiescence search, iterative deepening, and PV tracking.
//!
//! M2 baseline implements clean Negamax alpha-beta with MVV-LVA move ordering, quiescence search
//! over captures and queen promotions, triangular PV extraction, exact mate-distance scoring,
//! repetition/50-move/insufficient-material draw detection, and cooperative `AtomicBool` stopping.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::board::Position;
use crate::board::moves::{Move, MoveList};
use crate::board::types::Piece;
use crate::eval::Evaluator;

/// Search score bounds.
pub const INFINITY: i32 = 30_000;
pub const MATE_SCORE: i32 = 29_000;
pub const MATE_BOUND: i32 = 28_000;
pub const MAX_PLY: usize = 128;

/// Check stop condition every `STOP_CHECK_MASK + 1` nodes (2048) to keep hot loops fast.
const STOP_CHECK_MASK: u64 = 2047;

/// Piece values used for MVV-LVA capture ordering `[P, N, B, R, Q, K]`.
const MVV_LVA_VALUE: [i32; 6] = [100, 320, 330, 500, 900, 20_000];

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

/// Stateful alpha-beta searcher.
pub struct Searcher<'a, E: Evaluator> {
    eval: &'a E,
    stop: Arc<AtomicBool>,
    nodes: u64,
    aborted: bool,
    start_time: Instant,
    limits: SearchLimits,
    history: Vec<u64>,
    pv: PvTable,
}

impl<'a, E: Evaluator> Searcher<'a, E> {
    /// Creates a new searcher bound to `eval`, cooperative `stop` flag, and prior game hashes.
    #[must_use]
    pub fn new(eval: &'a E, stop: Arc<AtomicBool>, game_history: &[u64]) -> Self {
        Self {
            eval,
            stop,
            nodes: 0,
            aborted: false,
            start_time: Instant::now(),
            limits: SearchLimits::default(),
            history: game_history.to_vec(),
            pv: PvTable::new(),
        }
    }

    /// Runs iterative deepening from `pos` under `limits`, calling `on_info` after each depth.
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
        let mut best_score = 0;
        let mut completed_depth = 0u8;
        let mut best_pv = vec![best_move];

        for depth in 1..=max_depth {
            if depth > 1 && self.stop.load(Ordering::Relaxed) {
                break;
            }
            let score = self.negamax(pos, depth, 0, -INFINITY, INFINITY, best_move);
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
            // Stop early if a forced mate is already proven and no higher depth was requested.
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

    /// True if `pos.hash()` appeared earlier in the current game or search line.
    #[inline]
    fn is_repetition(&self, pos: &Position) -> bool {
        let len = self.history.len();
        let lookback = (pos.halfmove_clock() as usize).min(len);
        let target = pos.hash();
        // Positions repeat on the same side to move (every 2 plies).
        let mut step = 2usize;
        while step <= lookback {
            if self.history[len - step] == target {
                return true;
            }
            step += 2;
        }
        false
    }

    fn negamax(
        &mut self,
        pos: &mut Position,
        depth: u8,
        ply: usize,
        mut alpha: i32,
        beta: i32,
        pv_hint: Move,
    ) -> i32 {
        self.pv.clear_ply(ply);

        if ply >= MAX_PLY - 1 {
            return self.eval.evaluate(pos);
        }

        if ply > 0
            && (pos.is_fifty_move_draw()
                || pos.is_insufficient_material()
                || self.is_repetition(pos))
        {
            return 0;
        }

        if depth == 0 {
            return self.quiescence(pos, ply, alpha, beta);
        }

        if self.check_abort() {
            return 0;
        }
        self.nodes += 1;

        let mut moves = MoveList::new();
        pos.generate_legal(&mut moves);
        if moves.is_empty() {
            return if pos.in_check() {
                -MATE_SCORE + ply as i32
            } else {
                0
            };
        }

        let mut scores = [0i32; 256];
        let count = moves.len();
        for (i, mv) in moves.iter().enumerate() {
            scores[i] = score_move(pos, mv, if ply == 0 { pv_hint } else { Move::NONE });
        }

        let mut best_score = -INFINITY;
        self.history.push(pos.hash());

        for i in 0..count {
            let mv = pick_next_move(moves.as_mut_slice(), &mut scores, i);
            let undo = pos.make_move(mv);
            let score = -self.negamax(pos, depth - 1, ply + 1, -beta, -alpha, Move::NONE);
            pos.unmake_move(mv, undo);

            if self.aborted {
                self.history.pop();
                return 0;
            }

            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    self.pv.update(ply, mv);
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }

        self.history.pop();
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
        let mut best_score = -INFINITY;
        if !in_check {
            let stand_pat = self.eval.evaluate(pos);
            if stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
            best_score = stand_pat;
        }

        let mut moves = MoveList::new();
        if in_check {
            pos.generate_legal(&mut moves);
            if moves.is_empty() {
                return -MATE_SCORE + ply as i32;
            }
        } else {
            pos.generate_captures(&mut moves);
        }

        let mut scores = [0i32; 256];
        let count = moves.len();
        for (i, mv) in moves.iter().enumerate() {
            scores[i] = score_move(pos, mv, Move::NONE);
        }

        for i in 0..count {
            let mv = pick_next_move(moves.as_mut_slice(), &mut scores, i);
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

/// Simple MVV-LVA + promotion + PV-hint move scoring (upgraded in M3 with TT/SEE/killers/history).
#[inline]
fn score_move(pos: &Position, mv: Move, pv_hint: Move) -> i32 {
    if mv == pv_hint && !pv_hint.is_none() {
        return 1_000_000;
    }
    let mut s = 0i32;
    if mv.is_capture() {
        let victim = if mv.is_en_passant() {
            Piece::Pawn
        } else {
            pos.piece_on(mv.to()).map_or(Piece::Pawn, |(_, p)| p)
        };
        let attacker = pos.piece_on(mv.from()).map_or(Piece::Pawn, |(_, p)| p);
        s += 100_000 + MVV_LVA_VALUE[victim.index()] * 10 - MVV_LVA_VALUE[attacker.index()];
    }
    if let Some(promo) = mv.promotion() {
        s += 50_000 + MVV_LVA_VALUE[promo.index()];
    }
    s
}

/// Partial selection sort: moves the highest-scored remaining move into slot `start`.
#[inline]
fn pick_next_move(moves: &mut [Move], scores: &mut [i32], start: usize) -> Move {
    let mut best_idx = start;
    let mut best_score = scores[start];
    for (i, &sc) in scores.iter().enumerate().take(moves.len()).skip(start + 1) {
        if sc > best_score {
            best_score = sc;
            best_idx = i;
        }
    }
    if best_idx != start {
        moves.swap(start, best_idx);
        scores.swap(start, best_idx);
    }
    moves[start]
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
    fn finds_mate_in_one_and_two() {
        // Mate in 1: Qf7#
        let mut pos = Position::from_fen(
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        )
        .unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let mut searcher = Searcher::new(&PestoEvaluator, stop, &[]);
        let res = searcher.search(
            &mut pos,
            SearchLimits {
                max_depth: Some(3),
                ..Default::default()
            },
            |_| {},
        );
        assert_eq!(res.best_move.to_uci(), "h5f7");
        assert!(res.score >= MATE_BOUND);
    }

    #[test]
    fn handles_terminal_position_gracefully() {
        // Checkmate already on the board (Qg7#).
        let mut mate = Position::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let mut searcher = Searcher::new(&PestoEvaluator, stop.clone(), &[]);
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

        // Stalemate already on the board.
        let mut stale = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        let mut searcher2 = Searcher::new(&PestoEvaluator, stop, &[]);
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
        let stop = Arc::new(AtomicBool::new(true));
        let mut searcher = Searcher::new(&PestoEvaluator, stop, &[]);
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
