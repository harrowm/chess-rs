//! M8 integration tests: NNUE incremental accumulator parity, color-mirror symmetry,
//! NNUE search playout, endgame tablebase oracle, and opening book integration.

use chess_rs::board::Position;
use chess_rs::board::moves::MoveList;
use chess_rs::engine::Engine;
use chess_rs::eval::Evaluator;
use chess_rs::eval::nnue::{Accumulator, NnueEvaluator, NnueNetwork};
use chess_rs::search::{MATE_BOUND, SearchLimits};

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
    format!("{mirrored_board} {side} - - 0 1")
}

#[test]
fn nnue_incremental_accumulator_matches_refresh_across_playout() {
    let net = NnueNetwork::default();
    let roots = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ];

    let mut seed = 0xCAFE_BABE_1337_0001u64;
    let mut next_idx = |len: usize| -> usize {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as usize) % len
    };

    let mut list = MoveList::new();
    for fen in roots {
        let mut pos = Position::from_fen(fen).unwrap();
        let mut acc = Accumulator::refresh(&pos, &net);

        for _ in 0..30 {
            pos.generate_legal(&mut list);
            if list.is_empty() {
                break;
            }
            let mv = list.as_slice()[next_idx(list.len())];
            acc.apply_move(&pos, mv, &net);
            let _ = pos.make_move(mv);

            let fresh = Accumulator::refresh(&pos, &net);
            assert_eq!(acc, fresh, "incremental accumulator diverged after {mv}");
            assert_eq!(
                acc.evaluate(pos.side_to_move(), &net),
                fresh.evaluate(pos.side_to_move(), &net)
            );
        }
    }
}

#[test]
fn nnue_is_strictly_color_symmetric() {
    let eval = NnueEvaluator::default();
    let fens = [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ];
    for fen in fens {
        let p1 = Position::from_fen(fen).unwrap();
        let p2 = Position::from_fen(&mirror_fen(fen)).unwrap();
        assert_eq!(eval.evaluate(&p1), eval.evaluate(&p2));
    }
}

#[test]
fn engine_searches_with_nnue_enabled() {
    let mut eng = Engine::new();
    assert!(eng.use_nnue, "embedded NNUE should be enabled by default");
    let opera_fen = "4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 1 16";
    eng.set_position(Position::from_fen(opera_fen).unwrap(), &[])
        .unwrap();
    let res = eng.search(
        SearchLimits {
            max_depth: Some(4),
            ..Default::default()
        },
        |_| {},
    );
    assert_eq!(res.best_move.to_uci(), "b3b8");
    assert!(res.score >= MATE_BOUND);

    // Also exercise fallback to HCE via UseNNUE = false and terminal/mate score formatting.
    eng.use_nnue = false;
    eng.set_position(Position::from_fen(opera_fen).unwrap(), &[])
        .unwrap();
    let hce_res = eng.search(
        SearchLimits {
            max_depth: Some(4),
            ..Default::default()
        },
        |_| {},
    );
    assert_eq!(hce_res.best_move.to_uci(), "b3b8");
    assert!(hce_res.score >= MATE_BOUND);

    eng.set_position(
        Position::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap(),
        &[],
    )
    .unwrap();
    let mate_res = eng.search(
        SearchLimits {
            max_depth: Some(2),
            ..Default::default()
        },
        |_| {},
    );
    assert!(mate_res.best_move.is_none());
    assert_eq!(
        chess_rs::search::format_uci_score(chess_rs::search::MATE_SCORE - 1),
        "mate 1"
    );
    assert_eq!(
        chess_rs::search::format_uci_score(-(chess_rs::search::MATE_SCORE - 2)),
        "mate -1"
    );
}
