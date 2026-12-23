//! Deterministic benchmark suite (`chess-rs bench`) for regression and NPS tracking.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use crate::board::Position;
use crate::eval::Evaluator;
use crate::search::tt::TranspositionTable;
use crate::search::{SearchConfig, SearchLimits, Searcher};

/// Default depth for `bench`.
pub const DEFAULT_BENCH_DEPTH: u8 = 5;

/// Curated 20-position benchmark suite spanning openings, tactics, endgames, and pawn races.
pub const BENCH_FENS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bqkb1r/pp1ppppp/2n2n2/2p5/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 4 7",
    "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
    "r1b2rk1/2q1b1pp/p2ppn2/1p6/3QP3/1BN1B3/PPP3PP/R4RK1 w - - 0 12",
    "r2q1rk1/1b2bppp/p2p1n2/1pp5/4P3/1BP2N2/PP1P1PPP/RNBQR1K1 w - - 0 10",
    "4r1k1/p1pb1ppp/Qbp1r3/8/1P6/2Pq1B2/R2P1PPP/2B2RK1 b - - 0 1",
    "3r2k1/p2r1p1p/1p2p1p1/q4n2/3P4/PQ5P/1P1RNPP1/3R2K1 b - - 0 1",
    "8/5pk1/6p1/3P3p/1P6/6P1/5PKP/8 w - - 0 1",
    "8/2p5/8/p1p5/P1P5/1P6/6k1/4K3 w - - 0 1",
    "4k3/8/4K3/4P3/8/8/8/8 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
    "2b1k3/p4ppp/4p3/8/2B5/8/P4PPP/4K3 w - - 0 1",
    "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 w - - 6 5",
];

/// Aggregate benchmark outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BenchResult {
    pub depth: u8,
    pub positions: usize,
    pub total_nodes: u64,
    pub elapsed: Duration,
}

impl BenchResult {
    /// Nodes per second across the suite.
    #[must_use]
    pub fn nps(&self) -> u64 {
        let secs = self.elapsed.as_secs_f64().max(1e-9);
        (self.total_nodes as f64 / secs) as u64
    }
}

/// Runs the fixed-depth benchmark suite using `eval` and default `SearchConfig`.
pub fn run_bench<E: Evaluator>(eval: &E, depth: u8) -> BenchResult {
    run_bench_with_config(eval, SearchConfig::default(), depth)
}

/// Runs the fixed-depth benchmark suite using `eval` and explicit `config`.
pub fn run_bench_with_config<E: Evaluator>(
    eval: &E,
    config: SearchConfig,
    depth: u8,
) -> BenchResult {
    let start = Instant::now();
    let stop = Arc::new(AtomicBool::new(false));
    let tt = TranspositionTable::with_mb(16);
    let mut total_nodes = 0u64;

    for &fen in BENCH_FENS {
        tt.clear();
        let mut pos = Position::from_fen(fen).expect("bench FEN must be valid");
        let mut searcher = Searcher::with_config(eval, &tt, config, Arc::clone(&stop), &[]);
        let res = searcher.search(
            &mut pos,
            SearchLimits {
                max_depth: Some(depth),
                ..Default::default()
            },
            |_| {},
        );
        total_nodes += res.nodes;
    }

    BenchResult {
        depth,
        positions: BENCH_FENS.len(),
        total_nodes,
        elapsed: start.elapsed(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::pesto::PestoEvaluator;

    #[test]
    fn bench_is_deterministic_at_fixed_depth() {
        let r1 = run_bench(&PestoEvaluator, 2);
        let r2 = run_bench(&PestoEvaluator, 2);
        assert_eq!(r1.positions, BENCH_FENS.len());
        assert_eq!(r1.total_nodes, r2.total_nodes);
        assert!(r1.total_nodes > 0);
        assert!(r1.nps() > 0);
    }
}
