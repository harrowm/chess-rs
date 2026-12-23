//! M7 integration tests: Lazy SMP concurrency stress tests, NPS scaling, and cooperative stop.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use chess_rs::board::Position;
use chess_rs::board::moves::MoveList;
use chess_rs::engine::Engine;
use chess_rs::eval::hce::HceEvaluator;
use chess_rs::search::smp::search_smp;
use chess_rs::search::tt::TranspositionTable;
use chess_rs::search::{SearchConfig, SearchLimits};

#[test]
fn lazy_smp_scales_nodes_with_threads_on_timed_search() {
    let eval = HceEvaluator::default();
    let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    let limits = SearchLimits {
        soft_time_ms: None,
        hard_time_ms: Some(150),
        ..Default::default()
    };

    let tt1 = TranspositionTable::with_mb(4);
    let mut p1 = Position::from_fen(fen).unwrap();
    let r1 = search_smp(
        &mut p1,
        &eval,
        &tt1,
        SearchConfig::default(),
        Arc::new(AtomicBool::new(false)),
        &[],
        limits.clone(),
        1,
        |_| {},
    );

    let tt4 = TranspositionTable::with_mb(4);
    let mut p4 = Position::from_fen(fen).unwrap();
    let r4 = search_smp(
        &mut p4,
        &eval,
        &tt4,
        SearchConfig::default(),
        Arc::new(AtomicBool::new(false)),
        &[],
        limits,
        4,
        |_| {},
    );

    assert!(!r1.best_move.is_none());
    assert!(!r4.best_move.is_none());
    assert!(r1.nodes > 0 && r4.nodes > 0);
    // LLVM coverage instrumentation adds global profile-counter contention across threads,
    // so only enforce wall-clock multi-core NPS scaling in uninstrumented builds.
    #[cfg(not(coverage))]
    assert!(
        r4.nodes > r1.nodes,
        "expected 4-thread Lazy SMP to search more total nodes than 1 thread (1T={}, 4T={})",
        r1.nodes,
        r4.nodes
    );
}

#[test]
fn lazy_smp_handles_concurrent_small_tt_and_external_stop() {
    let mut eng = Engine::new();
    eng.set_hash_mb(1);
    eng.threads = 4;

    let stop = eng.stop_handle();
    let stopper = thread::spawn(move || {
        thread::sleep(Duration::from_millis(25));
        stop.store(true, Ordering::Relaxed);
    });

    let start = Instant::now();
    let res = eng.search(SearchLimits::default(), |_| {});
    stopper.join().unwrap();

    let mut legal = MoveList::new();
    eng.position().generate_legal(&mut legal);
    assert!(legal.as_slice().contains(&res.best_move));
    assert!(start.elapsed() < Duration::from_millis(300));
}
