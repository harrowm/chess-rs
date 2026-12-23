//! M4 integration tests: verifies pruning node reduction vs. M3 and positive SPRT Elo gain.

use chess_rs::engine::bench::run_bench_with_config;
use chess_rs::engine::sprt::run_match;
use chess_rs::eval::pesto::PestoEvaluator;
use chess_rs::search::{SearchConfig, SearchLimits};

#[test]
fn m4_pruning_sharply_reduces_nodes_vs_m3() {
    let m3 = run_bench_with_config(&PestoEvaluator, SearchConfig::m3_baseline(), 5);
    let m4 = run_bench_with_config(&PestoEvaluator, SearchConfig::default(), 5);
    assert!(
        m4.total_nodes * 3 < m3.total_nodes,
        "expected >=3x node reduction at depth 5 (m3={}, m4={})",
        m3.total_nodes,
        m4.total_nodes
    );
}

#[test]
fn m4_beats_m3_in_equal_node_selfplay_match() {
    // 8 balanced opening pairs (16 games) at fixed 15k nodes/move: M4 reaches much deeper plies
    // than M3 in the same node budget and should score positively.
    let score = run_match(
        &PestoEvaluator,
        SearchConfig::default(),
        &PestoEvaluator,
        SearchConfig::m3_baseline(),
        8,
        SearchLimits {
            max_nodes: Some(15_000),
            ..Default::default()
        },
    );
    assert_eq!(score.total(), 16);
    assert!(
        score.score_ratio() > 0.5,
        "expected M4 to beat M3 at equal nodes, got {score:?} (elo {:+.1})",
        score.elo_diff()
    );
}
