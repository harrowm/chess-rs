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

#[test]
fn syzygy_wdl_and_dtz_probing_with_real_tables() {
    use std::io::Cursor;
    use std::path::Path;

    use chess_rs::engine::tablebase::{TB_WIN_SCORE, Tablebase, Wdl};
    use chess_rs::uci::UciSession;

    let tb_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/syzygy");
    assert!(tb_dir.is_dir(), "missing Syzygy test fixtures");

    // 1. Direct Engine + Tablebase WDL & DTZ verification on KPvK and KQvK.
    {
        let mut eng = Engine::new();
        eng.set_hash_mb(1);
        let (ok, max_pieces) = eng.set_syzygy_path(&tb_dir);
        assert!(ok);
        assert_eq!(max_pieces, 3);
        assert!(eng.tablebase.has_syzygy());
        assert_eq!(eng.tablebase.max_pieces(), 3);

        // Winning KPvK (opposition won: White king on d6, pawn on e5, Black king on e8).
        let kpvk_win = Position::from_fen("4k3/8/3K4/4P3/8/8/8/8 w - - 0 1").unwrap();
        assert_eq!(eng.tablebase.probe_wdl(&kpvk_win), Some(Wdl::Win));
        let (mv, wdl, dtz) = eng
            .tablebase
            .probe_root_dtz(&kpvk_win)
            .expect("KPvK DTZ hit");
        assert_eq!(wdl, Wdl::Win);
        assert!(!mv.is_none());
        assert!(dtz > 0);

        // Drawn KPvK (Black holds opposition on e7 vs White pawn e5 / king e4).
        let kpvk_draw = Position::from_fen("8/4k3/8/4P3/4K3/8/8/8 w - - 0 1").unwrap();
        assert_eq!(eng.tablebase.probe_wdl(&kpvk_draw), Some(Wdl::Draw));

        // Losing KQvK for Black (White queen safe).
        let kqvk_loss = Position::from_fen("7k/8/8/8/8/8/3Q4/4K3 b - - 0 1").unwrap();
        assert_eq!(eng.tablebase.probe_wdl(&kqvk_loss), Some(Wdl::Loss));

        // Root DTZ instant probe in timed search (no max_depth / max_nodes).
        eng.set_position(kpvk_win.clone(), &[]).unwrap();
        let root_res = eng.search(
            SearchLimits {
                soft_time_ms: Some(100),
                hard_time_ms: Some(200),
                ..Default::default()
            },
            |_| {},
        );
        assert_eq!(root_res.nodes, 1);
        assert_eq!(root_res.score, TB_WIN_SCORE);
        assert!(!root_res.best_move.is_none());

        // In-search WDL probing (fixed depth bypasses root DTZ so pvs exercises WDL probes across SMP).
        eng.threads = 2;
        eng.syzygy_probe_depth = 1;
        // 4-piece position (`KQvKP`) that simplifies via Qxe2 directly into 3-piece `KQvK` inside pvs.
        let simplify = Position::from_fen("4k3/8/3K4/8/8/8/4p3/4Q3 w - - 0 1").unwrap();
        eng.set_position(simplify, &[]).unwrap();
        let search_res = eng.search(
            SearchLimits {
                max_depth: Some(5),
                ..Default::default()
            },
            |_| {},
        );
        assert!(!search_res.best_move.is_none());
        assert!(search_res.score > 10_000);

        // Also cover in-search WDL Win and Draw probes (Black king captures knight -> KPvK with White to move).
        eng.threads = 1;
        let win_simplify = Position::from_fen("4k3/3N4/3K4/4P3/8/8/8/8 b - - 0 1").unwrap();
        eng.set_position(win_simplify, &[]).unwrap();
        let _ = eng.search(
            SearchLimits {
                max_depth: Some(3),
                ..Default::default()
            },
            |_| {},
        );
        let draw_simplify = Position::from_fen("7k/6N1/8/8/8/7P/6K1/8 b - - 0 1").unwrap();
        eng.set_position(draw_simplify, &[]).unwrap();
        let _ = eng.search(
            SearchLimits {
                max_depth: Some(3),
                ..Default::default()
            },
            |_| {},
        );
        // `eng` drops here, releasing the pyrrhic singleton cleanly.
    }

    // 2. UCI `setoption name SyzygyPath` + `UCI_ShowWDL` end-to-end verification.
    let script = format!(
        "\
setoption name Hash value 1
setoption name UCI_ShowWDL value true
setoption name SyzygyPath value {}
setoption name SyzygyProbeDepth value 1
position fen 4k3/8/3K4/4P3/8/8/8/8 w - - 0 1
go movetime 100
quit
",
        tb_dir.display()
    );
    let mut session = UciSession::new();
    let mut out = Vec::new();
    session.run(Cursor::new(script), &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("loaded Syzygy tablebases"));
    assert!(text.contains("up to 3 pieces"));
    assert!(text.contains("score cp 20000 wdl 1000 0 0"));
    assert!(text.contains("bestmove "));
}
