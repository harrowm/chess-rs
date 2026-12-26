//! Lazy SMP multi-threaded search over the lockless shared `TranspositionTable`.
//!
//! When `threads == 1`, searches directly on the calling thread with zero spawning overhead and
//! 100% deterministic node counts. When `threads > 1`, spawns `threads - 1` helper workers via
//! `std::thread::scope` with staggered starting depths to maximize TT diversity, shutting down
//! helpers cooperatively via an `AtomicBool` as soon as the main thread completes.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;

use crate::board::Position;
use crate::engine::tablebase::EndgameTablebase;
use crate::eval::Evaluator;
use crate::search::history::HistoryTables;
use crate::search::tt::TranspositionTable;
use crate::search::{IterationInfo, SearchConfig, SearchLimits, SearchResult, Searcher};

/// Runs either a deterministic single-threaded search (`threads <= 1`) or a Lazy SMP parallel
/// search (`threads > 1`) over the shared lockless `tt`.
#[allow(clippy::too_many_arguments)]
pub fn search_smp<E: Evaluator, F>(
    pos: &mut Position,
    eval: &E,
    tt: &TranspositionTable,
    config: SearchConfig,
    stop: Arc<AtomicBool>,
    game_history: &[u64],
    limits: SearchLimits,
    threads: usize,
    on_info: F,
) -> SearchResult
where
    F: FnMut(&IterationInfo),
{
    let (res, _) = search_smp_with_heuristics_and_tb(
        pos,
        eval,
        tt,
        config,
        stop,
        game_history,
        limits,
        threads,
        HistoryTables::new(),
        false,
        None,
        1,
        on_info,
    );
    res
}

/// Runs Lazy SMP search while reusing persistent `HistoryTables` for the main worker (zero
/// per-move heap reallocation and cross-move move-ordering continuity).
#[allow(clippy::too_many_arguments)]
pub fn search_smp_with_heuristics<E: Evaluator, F>(
    pos: &mut Position,
    eval: &E,
    tt: &TranspositionTable,
    config: SearchConfig,
    stop: Arc<AtomicBool>,
    game_history: &[u64],
    limits: SearchLimits,
    threads: usize,
    heuristics: HistoryTables,
    heuristics_dirty: bool,
    on_info: F,
) -> (SearchResult, HistoryTables)
where
    F: FnMut(&IterationInfo),
{
    search_smp_with_heuristics_and_tb(
        pos,
        eval,
        tt,
        config,
        stop,
        game_history,
        limits,
        threads,
        heuristics,
        heuristics_dirty,
        None,
        1,
        on_info,
    )
}

/// Runs Lazy SMP search with persistent `HistoryTables` and optional in-search Syzygy WDL probing.
#[allow(clippy::too_many_arguments)]
pub fn search_smp_with_heuristics_and_tb<E: Evaluator, F>(
    pos: &mut Position,
    eval: &E,
    tt: &TranspositionTable,
    config: SearchConfig,
    stop: Arc<AtomicBool>,
    game_history: &[u64],
    limits: SearchLimits,
    threads: usize,
    heuristics: HistoryTables,
    heuristics_dirty: bool,
    tablebase: Option<&EndgameTablebase>,
    tb_probe_depth: u8,
    mut on_info: F,
) -> (SearchResult, HistoryTables)
where
    F: FnMut(&IterationInfo),
{
    let num_threads = threads.max(1);
    if num_threads == 1 {
        let mut searcher = Searcher::with_heuristics(
            eval,
            tt,
            config,
            stop,
            game_history,
            heuristics,
            heuristics_dirty,
        );
        searcher.set_tablebase(tablebase, tb_probe_depth);
        let res = searcher.search(pos, limits, on_info);
        return (res, searcher.into_heuristics());
    }

    let helper_stop = Arc::new(AtomicBool::new(false));
    let helper_nodes = AtomicU64::new(0);
    let root_pos = pos.clone();

    let (mut main_result, returned_heuristics) = thread::scope(|scope| {
        // Spawn helper workers sharing the lockless TT and Evaluator.
        for tid in 1..num_threads {
            let mut worker_pos = root_pos.clone();
            let h_stop = Arc::clone(&helper_stop);
            let ext_stop = Arc::clone(&stop);
            let h_nodes = &helper_nodes;

            // Helpers search without a soft time limit; they exit immediately when the main
            // thread finishes (via `helper_stop`) or if an external stop / hard limit triggers.
            let helper_limits = SearchLimits {
                max_depth: limits.max_depth.map(|d| d.saturating_add((tid % 2) as u8)),
                max_nodes: None,
                soft_time_ms: None,
                hard_time_ms: limits.hard_time_ms,
                ponder: limits.ponder.clone(),
            };
            let start_depth = 1 + (tid % 2) as u8;

            scope.spawn(move || {
                let mut worker = Searcher::with_config(eval, tt, config, h_stop, game_history);
                worker.set_external_stop(ext_stop);
                worker.set_start_depth(start_depth);
                worker.set_thread_id(tid);
                worker.set_helper(true);
                worker.set_tablebase(tablebase, tb_probe_depth);
                let res = worker.search(&mut worker_pos, helper_limits, |_| {});
                h_nodes.fetch_add(res.nodes, Ordering::Relaxed);
            });
        }

        // Main thread runs iterative deepening and emits UCI info.
        let mut main_worker = Searcher::with_heuristics(
            eval,
            tt,
            config,
            stop,
            game_history,
            heuristics,
            heuristics_dirty,
        );
        main_worker.set_tablebase(tablebase, tb_probe_depth);
        let res = main_worker.search(pos, limits, |info| {
            let mut combined = info.clone();
            combined.nodes += helper_nodes.load(Ordering::Relaxed);
            on_info(&combined);
        });

        // Signal all helpers to stop immediately before scope joins them.
        helper_stop.store(true, Ordering::Relaxed);
        (res, main_worker.into_heuristics())
    });

    main_result.nodes += helper_nodes.load(Ordering::Relaxed);
    (main_result, returned_heuristics)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::hce::HceEvaluator;

    #[test]
    fn single_and_multi_thread_search_both_find_mate() {
        let eval = HceEvaluator::default();
        let tt = TranspositionTable::with_mb(2);
        let mut pos =
            Position::from_fen("4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 1 16").unwrap();

        let r1 = search_smp(
            &mut pos,
            &eval,
            &tt,
            SearchConfig::default(),
            Arc::new(AtomicBool::new(false)),
            &[],
            SearchLimits {
                max_depth: Some(5),
                ..Default::default()
            },
            1,
            |_| {},
        );
        assert_eq!(r1.best_move.to_uci(), "b3b8");

        tt.clear();
        let mut infos = 0usize;
        let r4 = search_smp(
            &mut pos,
            &eval,
            &tt,
            SearchConfig::default(),
            Arc::new(AtomicBool::new(false)),
            &[],
            SearchLimits {
                max_depth: Some(5),
                ..Default::default()
            },
            4,
            |_| infos += 1,
        );
        assert_eq!(r4.best_move.to_uci(), "b3b8");
        assert!(infos >= 1);

        let (rh, _) = search_smp_with_heuristics(
            &mut pos,
            &eval,
            &tt,
            SearchConfig::default(),
            Arc::new(AtomicBool::new(false)),
            &[],
            SearchLimits {
                max_depth: Some(4),
                ..Default::default()
            },
            1,
            HistoryTables::new(),
            false,
            |_| {},
        );
        assert_eq!(rh.best_move.to_uci(), "b3b8");
    }
}
