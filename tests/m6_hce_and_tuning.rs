//! M6 integration tests: HCE color-mirror symmetry, positional chess concepts, and HCE vs. PeSTO
//! self-play strength comparison.

use chess_rs::board::Position;
use chess_rs::engine::sprt::run_match;
use chess_rs::eval::Evaluator;
use chess_rs::eval::hce::HceEvaluator;
use chess_rs::eval::pesto::PestoEvaluator;
use chess_rs::search::{SearchConfig, SearchLimits};

fn mirror_fen(fen: &str) -> String {
    let parts: Vec<&str> = fen.split_whitespace().collect();
    let mirrored_board: String = parts[0]
        .split('/')
        .rev()
        .map(|rank| {
            rank.chars()
                .map(|ch| {
                    if ch.is_ascii_uppercase() {
                        ch.to_ascii_lowercase()
                    } else if ch.is_ascii_lowercase() {
                        ch.to_ascii_uppercase()
                    } else {
                        ch
                    }
                })
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("/");
    let side = if parts[1] == "w" { "b" } else { "w" };
    let hmc = parts.get(4).copied().unwrap_or("0");
    let fmc = parts.get(5).copied().unwrap_or("1");
    format!("{mirrored_board} {side} - - {hmc} {fmc}")
}

#[test]
fn hce_is_strictly_color_symmetric() {
    let eval = HceEvaluator::default();
    let fens = [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "2b1k3/p4ppp/4p3/8/2B5/8/P4PPP/4K3 w - - 0 1",
        "6k1/5ppp/8/4N3/3P4/8/5PPP/R5K1 w - - 0 1",
    ];
    for fen in fens {
        let p1 = Position::from_fen(fen).unwrap();
        let p2 = Position::from_fen(&mirror_fen(fen)).unwrap();
        assert_eq!(
            eval.evaluate(&p1),
            eval.evaluate(&p2),
            "HCE asymmetry on FEN: {fen}"
        );
    }
}

#[test]
fn hce_rewards_positional_chess_features() {
    let eval = HceEvaluator::default();

    // Passed pawn on 6th rank vs blocked pawn on 2nd rank.
    let passed = Position::from_fen("4k3/8/4P3/8/8/8/8/4K3 w - - 0 1").unwrap();
    let unpassed = Position::from_fen("4k3/4p3/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
    assert!(eval.evaluate_white_raw(&passed) > eval.evaluate_white_raw(&unpassed) + 100);

    // Bishop pair beats single bishop + knight on open board.
    let bp = Position::from_fen("4k3/8/8/8/2B2B2/8/8/4K3 w - - 0 1").unwrap();
    let bn = Position::from_fen("4k3/8/8/8/2B2N2/8/8/4K3 w - - 0 1").unwrap();
    assert!(eval.evaluate_white_raw(&bp) > eval.evaluate_white_raw(&bn) + 20);

    // Castled king with intact pawn shield beats exposed king on open files.
    let shielded = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1").unwrap();
    let exposed = Position::from_fen("6k1/5ppp/8/8/8/5P2/8/6K1 w - - 0 1").unwrap();
    assert!(eval.evaluate_white_raw(&shielded) > eval.evaluate_white_raw(&exposed) + 100);

    // Opposite-colored bishops endgame damps material lead relative to same-colored bishops.
    let ocb = Position::from_fen("2b1k3/8/8/3PP3/8/8/8/2B1K3 w - - 0 1").unwrap();
    let scb = Position::from_fen("3bk3/8/8/3PP3/8/8/8/2B1K3 w - - 0 1").unwrap();
    assert!(eval.evaluate_white_raw(&ocb) < eval.evaluate_white_raw(&scb));

    // Tarrasch's rule: friendly rook behind passed pawn beats rook in front of it.
    let rook_behind = Position::from_fen("8/7k/4P3/8/8/4R3/8/7K w - - 0 1").unwrap();
    let rook_front = Position::from_fen("4R3/7k/4P3/8/8/8/8/7K w - - 0 1").unwrap();
    assert!(eval.evaluate_white_raw(&rook_behind) > eval.evaluate_white_raw(&rook_front));

    // Enemy rook behind our passed pawn lowers our score compared to rook in front of it.
    let enemy_behind = Position::from_fen("7k/8/4P3/8/8/4r3/8/7K w - - 0 1").unwrap();
    let enemy_front = Position::from_fen("4r2k/8/4P3/8/8/8/8/7K w - - 0 1").unwrap();
    assert!(eval.evaluate_white_raw(&enemy_behind) < eval.evaluate_white_raw(&enemy_front));

    // Mop-up evaluation rewards pushing lone defending king to corner vs center (both colors).
    let edge_king = Position::from_fen("7k/8/5K2/8/8/8/R7/8 w - - 0 1").unwrap();
    let center_king = Position::from_fen("8/8/8/3k4/8/5K2/R7/8 w - - 0 1").unwrap();
    assert!(eval.evaluate_white_raw(&edge_king) > eval.evaluate_white_raw(&center_king));
    let black_mopup = Position::from_fen("8/3r4/5k2/8/8/8/8/7K b - - 0 1").unwrap();
    assert!(eval.evaluate_white_raw(&black_mopup) < -500);

    // Pawnless leading side with minor advantage is damped toward drawishness.
    let kn_vs_k = Position::from_fen("4k3/8/8/8/4N3/8/8/4K3 w - - 0 1").unwrap();
    assert!(eval.evaluate_white_raw(&kn_vs_k).abs() < 150);
    let k_vs_kn = Position::from_fen("4k3/8/8/8/4n3/8/8/4K3 b - - 0 1").unwrap();
    assert!(eval.evaluate_white_raw(&k_vs_kn).abs() < 150);

    // 50-move urgency decay lowers evaluation as halfmove clock rises.
    let fresh = Position::from_fen("6k1/8/4PP2/8/8/8/4R3/6K1 w - - 0 40").unwrap();
    let stale = Position::from_fen("6k1/8/4PP2/8/8/8/4R3/6K1 w - - 70 75").unwrap();
    assert!(eval.evaluate_white_raw(&fresh) > eval.evaluate_white_raw(&stale) + 100);
}

#[test]
fn hce_outperforms_pesto_in_equal_node_match() {
    // Use fixed M3 search (TT + PVS + QSearch) to isolate HCE vs PeSTO evaluation strength
    // without noise from NNUE-tuned selectivity changes.
    let hce = HceEvaluator::default();
    let score = run_match(
        &hce,
        SearchConfig::m3_baseline(),
        &PestoEvaluator,
        SearchConfig::m3_baseline(),
        10,
        SearchLimits {
            max_nodes: Some(15_000),
            ..Default::default()
        },
    );
    assert_eq!(score.total(), 20);
    assert!(
        score.score_ratio() >= 0.5,
        "expected HCE >= PeSTO at equal nodes, got {score:?} (elo {:+.1})",
        score.elo_diff()
    );
}
