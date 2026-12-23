//! M2 integration tests: tactical puzzles (mate-in-1/2/3, tactics, stalemate/repetition
//! avoidance) and complete self-play games via `Engine`.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use chess_rs::board::Position;
use chess_rs::board::moves::MoveList;
use chess_rs::engine::Engine;
use chess_rs::eval::pesto::PestoEvaluator;
use chess_rs::search::tt::TranspositionTable;
use chess_rs::search::{MATE_BOUND, SearchLimits, Searcher};

#[test]
fn solves_mate_in_one_two_and_three() {
    let tt = TranspositionTable::with_entries(4096);
    // Mate in 1: White plays Ra8#
    let mut m1 = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1").unwrap();
    let mut s = Searcher::new(&PestoEvaluator, &tt, Arc::new(AtomicBool::new(false)), &[]);
    let r1 = s.search(
        &mut m1,
        SearchLimits {
            max_depth: Some(2),
            ..Default::default()
        },
        |_| {},
    );
    assert_eq!(r1.best_move.to_uci(), "a1a8");
    assert!(r1.score >= MATE_BOUND);

    // Forced Mate in 2 (Morphy's Opera Game): 1. Qb8+! Nxb8 2. Rd8#
    let mut m2 =
        Position::from_fen("4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 1 16").unwrap();
    let r2 = s.search(
        &mut m2,
        SearchLimits {
            max_depth: Some(4),
            ..Default::default()
        },
        |_| {},
    );
    assert_eq!(r2.best_move.to_uci(), "b3b8");
    assert!(r2.score >= MATE_BOUND);

    // Forced Mate in 3 (Alekhine's Gun): 1. Qe8+ Rxe8 2. Rxe8+ Rxe8 3. Rxe8#
    let mut m3 = Position::from_fen("2rr2k1/5ppp/8/8/8/4Q3/4RPPP/4R1K1 w - - 0 1").unwrap();
    let r3 = s.search(
        &mut m3,
        SearchLimits {
            max_depth: Some(6),
            ..Default::default()
        },
        |_| {},
    );
    assert_eq!(r3.best_move.to_uci(), "e3e8");
    assert!(
        r3.score >= MATE_BOUND,
        "expected forced mate, got {}",
        r3.score
    );
}

#[test]
fn captures_undefended_queen_and_avoids_repetition_when_winning() {
    let tt = TranspositionTable::with_entries(4096);
    // Undefended queen on d5.
    let mut pos = Position::from_fen("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1").unwrap();
    let mut s = Searcher::new(&PestoEvaluator, &tt, Arc::new(AtomicBool::new(false)), &[]);
    let res = s.search(
        &mut pos,
        SearchLimits {
            max_depth: Some(3),
            ..Default::default()
        },
        |_| {},
    );
    assert_eq!(res.best_move.to_uci(), "d2d5");

    // Winning side avoids stalemate when mating with Queen + King vs King.
    let mut win = Position::from_fen("7k/8/5K2/6Q1/8/8/8/8 w - - 0 1").unwrap();
    let r = s.search(
        &mut win,
        SearchLimits {
            max_depth: Some(3),
            ..Default::default()
        },
        |_| {},
    );
    assert_eq!(r.best_move.to_uci(), "g5g7");
}

#[test]
fn engine_plays_legal_selfplay_game() {
    let mut eng = Engine::new();
    let mut list = MoveList::new();
    let mut plies = 0;

    while plies < 40 {
        eng.position().generate_legal(&mut list);
        if list.is_empty()
            || eng.position().is_fifty_move_draw()
            || eng.position().is_insufficient_material()
        {
            break;
        }
        let res = eng.search(
            SearchLimits {
                max_depth: Some(2),
                ..Default::default()
            },
            |_| {},
        );
        assert!(list.as_slice().contains(&res.best_move));
        eng.play_move(res.best_move);
        plies += 1;
    }
    assert!(plies > 10);
}
