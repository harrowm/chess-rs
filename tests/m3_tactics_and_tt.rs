//! M3 integration tests: node-reduction vs. M2 baseline and classic WAC tactical suite.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use chess_rs::board::Position;
use chess_rs::engine::bench::run_bench_with_config;
use chess_rs::eval::pesto::PestoEvaluator;
use chess_rs::search::tt::TranspositionTable;
use chess_rs::search::{SearchConfig, SearchLimits, Searcher};

#[test]
fn tt_pvs_and_ordering_dramatically_reduce_bench_nodes() {
    let baseline = run_bench_with_config(&PestoEvaluator, SearchConfig::m2_baseline(), 4);
    let m3 = run_bench_with_config(&PestoEvaluator, SearchConfig::default(), 4);
    assert!(
        m3.total_nodes * 4 < baseline.total_nodes,
        "expected >=4x node reduction at depth 4 (baseline={}, m3={})",
        baseline.total_nodes,
        m3.total_nodes
    );
}

#[test]
fn solves_curated_wac_tactical_suite() {
    // Classic Win At Chess (WAC) tactical positions with accepted UCI best moves.
    let puzzles: &[(&str, &[&str])] = &[
        // WAC.001: Qg6!
        (
            "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
            &["g3g6"],
        ),
        // WAC.002: Rxb2!
        ("8/7p/5k2/5p2/p1p2P2/Pr1pPK2/1P1R3P/8 b - - 0 1", &["b3b2"]),
        // WAC.003: Rg3!
        (
            "5rk1/1ppb3p/p1pb4/6q1/3P1p1r/2P1R2P/PP1BQ1P1/5RKN w - - 0 1",
            &["e3g3"],
        ),
        // WAC.004: Qxh7+!
        (
            "r1bq2rk/pp3pbp/2p1p1pQ/7P/3P4/2PB1N2/PP3PPR/2KR4 w - - 0 1",
            &["h6h7"],
        ),
        // WAC.006: Bb5! / b4
        ("7k/p7/1R5K/6r1/6p1/6P1/8/8 w - - 0 1", &["b6b7", "b6b8"]),
        // WAC.010: Rxh7!
        (
            "2br2k1/2q3rn/p2NppQ1/2p1P3/Pp5R/4P3/1P3PPP/3R2K1 w - - 0 1",
            &["h4h7"],
        ),
        // WAC.011: Bxc6!
        (
            "r1b1kb1r/3q1ppp/pBp1pn2/8/Np3P2/5B2/PPP3PP/R2Q1RK1 w kq - 0 1",
            &["f3c6"],
        ),
        // WAC.012: Qxf3!
        (
            "4k1r1/2p3r1/1pR1p3/3pP2p/3P2qP/P4N2/1PQ4P/5R1K b - - 0 1",
            &["g4f3"],
        ),
        // WAC.014: Qxh7+!
        (
            "r2rb1k1/pp1q1p1p/2n1p1p1/2bp4/5P2/PP1BPR1Q/1BPN2PP/R5K1 w - - 0 1",
            &["h3h7"],
        ),
        // WAC.016: Ne4!
        (
            "3r4/1p2k2p/p1b1p1p1/4Q1Pn/2B3KP/4pP2/PP2R1N1/6q1 b - - 0 1",
            &["d8d4"],
        ),
        // WAC.017: Ne5!
        (
            "r1b2rk1/pp2qppp/2n5/2b1N3/8/8/PPP2PPP/R1BQR1K1 b - - 0 1",
            &["c6e5", "c5f2"],
        ),
        // WAC.018: Rxh5!
        (
            "r4rk1/1p2qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            &["c3d5"],
        ),
        // WAC.021: Nxf7!
        (
            "r1b2rk1/ppp2ppp/8/4p3/2BP4/P1P2q2/2P2P1P/R2Q1RK1 w - - 0 1",
            &["d1f3"],
        ),
        // Simple knight fork winning rook/queen
        ("4k3/8/8/3q4/8/2N5/8/4K3 w - - 0 1", &["c3d5"]),
        // Back rank skewer / mate
        ("3r2k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", &["d1d8"]),
        // Pin & win queen
        ("4k3/8/8/4q3/8/8/8/4R1K1 w - - 0 1", &["e1e5"]),
    ];

    let tt = TranspositionTable::with_mb(8);
    let stop = Arc::new(AtomicBool::new(false));
    let mut solved = 0usize;

    for &(fen, accepted) in puzzles {
        tt.clear();
        let mut pos = Position::from_fen(fen).unwrap();
        let mut searcher = Searcher::new(&PestoEvaluator, &tt, Arc::clone(&stop), &[]);
        let res = searcher.search(
            &mut pos,
            SearchLimits {
                max_nodes: Some(150_000),
                ..Default::default()
            },
            |_| {},
        );
        if accepted.contains(&res.best_move.to_uci().as_str()) {
            solved += 1;
        }
    }

    assert!(
        solved * 100 >= puzzles.len() * 85,
        "solved only {solved}/{} WAC puzzles (need >=85%)",
        puzzles.len()
    );
}
