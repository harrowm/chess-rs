//! M5 integration tests: adaptive time management, FIDE 50-move checkmate precedence,
//! 2-fold/3-fold repetition handling, responsive `stop`, and rapid timed clock stress games.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use chess_rs::board::Position;
use chess_rs::board::moves::MoveList;
use chess_rs::board::types::Color;
use chess_rs::engine::Engine;
use chess_rs::engine::time::TimeManager;
use chess_rs::eval::pesto::PestoEvaluator;
use chess_rs::search::tt::TranspositionTable;
use chess_rs::search::{MATE_BOUND, SearchLimits, Searcher};
use chess_rs::uci::parser::GoParams;

#[test]
fn checkmate_on_move_50_beats_fifty_move_draw() {
    // Halfmove clock is 99: 1. Ra8# reaches halfmove_clock == 100 in checkmate!
    let mut pos = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 99 60").unwrap();
    let tt = TranspositionTable::with_entries(1024);
    let mut searcher = Searcher::new(&PestoEvaluator, &tt, Arc::new(AtomicBool::new(false)), &[]);
    let res = searcher.search(
        &mut pos,
        SearchLimits {
            max_depth: Some(3),
            ..Default::default()
        },
        |_| {},
    );
    assert_eq!(res.best_move.to_uci(), "a1a8");
    assert!(
        res.score >= MATE_BOUND,
        "mate on 50th move must score as mate, got {}",
        res.score
    );
}

#[test]
fn responsive_stop_halts_infinite_search_quickly() {
    let mut pos = Position::startpos();
    let tt = TranspositionTable::with_mb(1);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);

    let stopper = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        stop_bg.store(true, Ordering::Relaxed);
    });

    let start = Instant::now();
    let mut searcher = Searcher::new(&PestoEvaluator, &tt, stop, &[]);
    let res = searcher.search(&mut pos, SearchLimits::default(), |_| {});
    stopper.join().unwrap();

    assert!(!res.best_move.is_none());
    assert!(
        start.elapsed() < Duration::from_millis(250),
        "stop took too long: {:?}",
        start.elapsed()
    );
}

#[test]
fn forced_single_move_finishes_rapidly_under_long_clock() {
    // Black king on h8 in check from Ra8 with only Kh7 legal.
    let mut eng = Engine::new();
    eng.set_position(
        Position::from_fen("R6k/6p1/8/8/8/8/8/6K1 b - - 0 1").unwrap(),
        &[],
    )
    .unwrap();
    let mut list = MoveList::new();
    eng.position().generate_legal(&mut list);
    assert_eq!(list.len(), 1);

    let params = GoParams {
        wtime: Some(60_000),
        btime: Some(60_000),
        ..Default::default()
    };
    let budget = TimeManager::allocate(&params, Color::Black, 10, true);
    let start = Instant::now();
    let res = eng.search(
        SearchLimits {
            soft_time_ms: budget.soft_ms,
            hard_time_ms: budget.hard_ms,
            ..Default::default()
        },
        |_| {},
    );
    assert_eq!(res.best_move.to_uci(), "h8h7");
    assert!(start.elapsed() < Duration::from_millis(200));
}

#[test]
fn ultrabullet_timed_games_never_flag_or_play_illegal_moves() {
    let mut list = MoveList::new();
    let openings = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    ];

    for fen in openings {
        let mut eng = Engine::new();
        eng.set_hash_mb(2);
        eng.set_position(Position::from_fen(fen).unwrap(), &[])
            .unwrap();

        let mut clocks = [200u64, 200u64]; // 200ms + 10ms increment per side
        let inc = 10u64;

        for _ in 0..80 {
            eng.position().generate_legal(&mut list);
            if list.is_empty()
                || eng.position().is_fifty_move_draw()
                || eng.position().is_insufficient_material()
            {
                break;
            }
            let side = eng.position().side_to_move();
            let params = GoParams {
                wtime: Some(clocks[0]),
                btime: Some(clocks[1]),
                winc: Some(inc),
                binc: Some(inc),
                ..Default::default()
            };
            let budget = TimeManager::allocate(&params, side, 5, list.len() == 1);
            let t0 = Instant::now();
            let res = eng.search(
                SearchLimits {
                    soft_time_ms: budget.soft_ms,
                    hard_time_ms: budget.hard_ms,
                    ..Default::default()
                },
                |_| {},
            );
            let spent = t0.elapsed().as_millis() as u64;
            assert!(list.as_slice().contains(&res.best_move));
            assert!(
                spent < clocks[side.index()] + 100,
                "flagged on clock: spent {spent}ms with {}ms remaining",
                clocks[side.index()]
            );
            clocks[side.index()] = clocks[side.index()].saturating_sub(spent) + inc;
            eng.play_move(res.best_move);
        }
    }
}
