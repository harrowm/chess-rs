//! M1 integration tests: standard Perft suites, `shakmaty` differential oracle, and `proptest`
//! invariants across random legal playouts.

use std::collections::BTreeSet;

use chess_rs::board::Position;
use chess_rs::board::moves::MoveList;
use proptest::prelude::*;
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Position as ShakmatyPosition};

/// Verifies our legal move set and check status match `shakmaty` identically on `fen`.
fn assert_matches_shakmaty(fen: &str) {
    let pos = Position::from_fen(fen).unwrap_or_else(|e| panic!("chess-rs rejected {fen}: {e}"));
    let mut list = MoveList::new();
    pos.generate_legal(&mut list);
    let ours: BTreeSet<String> = list.iter().map(|m| m.to_uci()).collect();

    let parsed: Fen = fen
        .parse()
        .unwrap_or_else(|e| panic!("shakmaty rejected {fen}: {e}"));
    let ref_pos: Chess = parsed
        .into_position(CastlingMode::Standard)
        .unwrap_or_else(|e| panic!("shakmaty invalid pos {fen}: {e}"));
    let theirs: BTreeSet<String> = ref_pos
        .legal_moves()
        .into_iter()
        .map(|m| UciMove::from_move(m, CastlingMode::Standard).to_string())
        .collect();

    assert_eq!(ours, theirs, "move mismatch on FEN: {fen}");
    assert_eq!(
        pos.in_check(),
        ref_pos.is_check(),
        "check mismatch on FEN: {fen}"
    );
}

#[test]
fn perft_standard_chess_programming_wiki_suite() {
    let cases: &[(&str, &[(u32, u64)])] = &[
        // Position 1: Startpos
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            &[(1, 20), (2, 400), (3, 8_902), (4, 197_281), (5, 4_865_609)],
        ),
        // Position 2: Kiwipete
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            &[(1, 48), (2, 2_039), (3, 97_862), (4, 4_085_603)],
        ),
        // Position 3: En passant + pins
        (
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            &[(1, 14), (2, 191), (3, 2_812), (4, 43_238), (5, 674_624)],
        ),
        // Position 4: Castling + promotions
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            &[(1, 6), (2, 264), (3, 9_467), (4, 422_333)],
        ),
        // Position 4 mirrored
        (
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
            &[(1, 6), (2, 264), (3, 9_467), (4, 422_333)],
        ),
        // Position 5: Promotions, discovered checks, castling
        (
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            &[(1, 44), (2, 1_486), (3, 62_379), (4, 2_103_487)],
        ),
        // Position 6: Steven Edwards
        (
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            &[(1, 46), (2, 2_079), (3, 89_890), (4, 3_894_594)],
        ),
    ];

    for &(fen, depths) in cases {
        assert_matches_shakmaty(fen);
        let mut pos = Position::from_fen(fen).expect("valid FEN");
        for &(depth, expected) in depths {
            assert_eq!(
                pos.perft(depth),
                expected,
                "perft({depth}) failed on FEN: {fen}"
            );
        }
    }
}

#[test]
fn differential_oracle_tricky_edge_cases() {
    let fens = [
        // Horizontal en passant pin (white king on a5, black rook on h5, pawns on b5/c5)
        "8/8/8/K1pP3r/8/8/8/7k w - c6 0 1",
        // En passant capturing checking pawn
        "8/8/8/3pP3/4K3/8/8/7k w - d6 0 1",
        // En passant blocking a diagonal check
        "8/8/5b2/3pP3/8/2K5/8/7k w - d6 0 1",
        // Double check (only king moves legal)
        "4k3/8/8/1b6/8/4n3/4P3/4K3 w - - 0 1",
        // Castling blocked by attack on f1/d1/g1/c1
        "4k2r/8/8/8/8/8/5r2/R3K2R w KQ - 0 1",
        "4k2r/8/8/8/8/8/3r4/R3K2R w KQ - 0 1",
        "4k2r/8/8/8/8/8/2r5/R3K2R w KQ - 0 1",
        // Castling when b1 is attacked (still legal!)
        "4k2r/8/8/8/8/8/1r6/R3K2R w KQ - 0 1",
        // Black castling scenarios
        "r3k2r/8/8/8/8/8/5R2/4K3 b kq - 0 1",
        "r3k2r/8/8/8/8/8/1R6/4K3 b kq - 0 1",
        // Promotions in check & pinned promotions
        "1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/p6R/1N2K3 b - - 0 1",
        // Checkmate & stalemate positions
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
        "7k/5Q2/7K/8/8/8/8/8 b - - 0 1",
        "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
        // All four promotion types + captures
        "1r1q1k2/2P5/8/8/8/8/2p5/1R1Q1K2 w - - 0 1",
        "1r1q1k2/2P5/8/8/8/8/2p5/1R1Q1K2 b - - 0 1",
    ];

    for fen in fens {
        assert_matches_shakmaty(fen);
    }
}

#[test]
fn differential_oracle_random_playouts_and_unmake() {
    let roots = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ];

    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next_usize = |bound: usize| -> usize {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as usize) % bound
    };

    for root in roots {
        let mut pos = Position::from_fen(root).unwrap();
        let mut stack = Vec::new();
        let mut list = MoveList::new();

        for _ in 0..40 {
            assert_matches_shakmaty(&pos.to_fen());
            pos.generate_legal(&mut list);
            if list.is_empty() {
                break;
            }
            let mv = list.as_slice()[next_usize(list.len())];
            let before = pos.clone();
            let undo = pos.make_move(mv);
            assert_eq!(pos.hash(), pos.compute_hash_from_scratch());
            assert_eq!(pos.pawn_hash(), pos.compute_pawn_hash_from_scratch());
            stack.push((mv, undo, before));
        }

        while let Some((mv, undo, before)) = stack.pop() {
            pos.unmake_move(mv, undo);
            assert_eq!(pos, before);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn random_move_sequences_preserve_invariants(choices in prop::collection::vec(0usize..256, 1..30)) {
        let mut pos = Position::startpos();
        let mut history = Vec::new();
        let mut list = MoveList::new();

        for choice in choices {
            pos.generate_legal(&mut list);
            if list.is_empty() {
                break;
            }
            let mv = list.as_slice()[choice % list.len()];
            let snapshot = pos.clone();
            let undo = pos.make_move(mv);

            prop_assert_eq!(pos.hash(), pos.compute_hash_from_scratch());
            prop_assert_eq!(pos.pawn_hash(), pos.compute_pawn_hash_from_scratch());
            let reparsed = Position::from_fen(&pos.to_fen()).unwrap();
            prop_assert_eq!(&pos, &reparsed);

            history.push((mv, undo, snapshot));
        }

        while let Some((mv, undo, snapshot)) = history.pop() {
            pos.unmake_move(mv, undo);
            prop_assert_eq!(&pos, &snapshot);
        }
    }
}
