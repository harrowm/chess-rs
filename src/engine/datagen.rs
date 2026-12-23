//! Multi-threaded self-play data generator producing quiet `(FEN | score_cp | wdl)` samples.
//!
//! Output files feed directly into both Stage 2 Texel HCE tuning (`eval::texel`) and future
//! Stage 3 NNUE training (`eval::nnue`), with zero external crate dependencies.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::board::Position;
use crate::board::moves::MoveList;
use crate::board::types::Color;
use crate::eval::Evaluator;
use crate::eval::nnue::NnueEvaluator;
use crate::search::history::HistoryTables;
use crate::search::tt::TranspositionTable;
use crate::search::{MATE_BOUND, SearchConfig, SearchLimits, Searcher};

/// Configuration for multi-threaded self-play data generation.
#[derive(Debug, Clone)]
pub struct DatagenConfig {
    /// Total self-play games to generate across all worker threads.
    pub games: usize,
    /// Number of worker threads.
    pub threads: usize,
    /// Fixed node budget per move during self-play.
    pub nodes_per_move: u64,
    /// Number of random legal opening plies played before search begins (ensures diversity).
    pub random_plies: usize,
    /// Maximum quiet samples retained per game (`0` = keep all; e.g. `12` decorrelates games).
    pub max_samples_per_game: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for DatagenConfig {
    fn default() -> Self {
        Self {
            games: 1000,
            threads: 4,
            nodes_per_move: 5000,
            random_plies: 8,
            max_samples_per_game: 12,
            seed: 0xC4E5_5251_D47A_6E01,
        }
    }
}

/// Summary statistics returned after a datagen run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatagenStats {
    pub games_completed: usize,
    pub samples_written: usize,
}

/// Periodic progress snapshot reported during multi-threaded self-play datagen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatagenProgress {
    pub games_completed: usize,
    pub delta_games: usize,
    pub total_games: usize,
    pub samples_written: usize,
    pub elapsed: Duration,
}

/// A single quiet labeled self-play sample from White's perspective.
#[derive(Debug, Clone, PartialEq)]
pub struct DatagenSample {
    pub fen: String,
    pub score_cp: i32,
    pub wdl: f64,
}

impl DatagenSample {
    /// Formats a sample as `FEN | score_cp | wdl`.
    #[must_use]
    pub fn to_line(&self) -> String {
        format!("{} | {} | {:.1}", self.fen, self.score_cp, self.wdl)
    }

    /// Parses a `FEN | score_cp | wdl` line produced by `datagen`.
    pub fn parse_line(line: &str) -> Option<Self> {
        let mut parts = line.split('|');
        let fen = parts.next()?.trim();
        let score_cp: i32 = parts.next()?.trim().parse().ok()?;
        let wdl: f64 = parts.next()?.trim().parse().ok()?;
        if fen.is_empty() || !(0.0..=1.0).contains(&wdl) {
            return None;
        }
        Some(Self {
            fen: fen.to_string(),
            score_cp,
            wdl,
        })
    }
}

/// Minimal deterministic SplitMix64 PRNG for opening randomization (zero dependencies).
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Plays a single randomized self-play game from `startpos` and returns its filtered quiet samples.
fn play_datagen_game<E: Evaluator>(
    eval: &E,
    tt: &TranspositionTable,
    heuristics: &mut Option<HistoryTables>,
    rng: &mut SplitMix64,
    nodes_per_move: u64,
    random_plies: usize,
    max_samples_per_game: usize,
) -> Vec<DatagenSample> {
    let mut pos = Position::startpos();
    let mut history = Vec::with_capacity(256);
    let mut list = MoveList::new();

    // Play `random_plies` random legal moves to diversify openings.
    for _ in 0..random_plies {
        pos.generate_legal(&mut list);
        if list.is_empty() {
            return Vec::new();
        }
        let idx = (rng.next_u64() as usize) % list.len();
        let mv = list.as_slice()[idx];
        history.push(pos.hash());
        let _ = pos.make_move(mv);
    }

    let mut samples =
        play_datagen_from_position(pos, history, eval, tt, heuristics, nodes_per_move);
    if max_samples_per_game > 0 && samples.len() > max_samples_per_game {
        let len = samples.len();
        let mut thinned = Vec::with_capacity(max_samples_per_game);
        for i in 0..max_samples_per_game {
            let pick = (i * len) / max_samples_per_game;
            thinned.push(samples[pick].clone());
        }
        samples = thinned;
    }
    samples
}

/// Continues a self-play game from `pos`, returning filtered quiet samples labeled with the outcome.
fn play_datagen_from_position<E: Evaluator>(
    mut pos: Position,
    mut history: Vec<u64>,
    eval: &E,
    tt: &TranspositionTable,
    heuristics: &mut Option<HistoryTables>,
    nodes_per_move: u64,
) -> Vec<DatagenSample> {
    let mut list = MoveList::new();
    tt.clear();
    if let Some(h) = heuristics.as_mut() {
        h.clear();
    }

    let stop = Arc::new(AtomicBool::new(false));
    let limits = SearchLimits {
        max_nodes: Some(nodes_per_move),
        ..Default::default()
    };

    let mut pending: Vec<(String, i32)> = Vec::with_capacity(96);
    let mut win_streak = 0i8;
    let mut draw_streak = 0u8;
    let mut wdl = 0.5f64;

    for ply in 0..220usize {
        pos.generate_legal(&mut list);
        if list.is_empty() {
            wdl = if pos.in_check() {
                match pos.side_to_move() {
                    Color::White => 0.0,
                    Color::Black => 1.0,
                }
            } else {
                0.5
            };
            break;
        }
        if pos.is_fifty_move_draw() || pos.is_insufficient_material() {
            wdl = 0.5;
            break;
        }
        if history.iter().filter(|&&h| h == pos.hash()).count() >= 2 {
            wdl = 0.5;
            break;
        }

        let h = heuristics.take().unwrap_or_default();
        let mut searcher = Searcher::with_heuristics(
            eval,
            tt,
            SearchConfig::default(),
            Arc::clone(&stop),
            &history,
            h,
            ply > 0,
        );
        let res = searcher.search(&mut pos, limits.clone(), |_| {});
        *heuristics = Some(searcher.into_heuristics());

        if res.best_move.is_none() {
            wdl = 0.5;
            break;
        }

        let white_cp = match pos.side_to_move() {
            Color::White => res.score,
            Color::Black => -res.score,
        };

        // Record only quiet, non-check, non-extreme positions past the opening shuffle.
        let is_quiet = !res.best_move.is_capture() && !res.best_move.is_promotion();
        if ply >= 2 && !pos.in_check() && is_quiet && white_cp.abs() < 2000 {
            pending.push((pos.to_fen(), white_cp));
        }

        if white_cp >= 800 || white_cp >= MATE_BOUND {
            win_streak = (win_streak + 1).max(1);
            draw_streak = 0;
            if win_streak >= 4 {
                wdl = 1.0;
                break;
            }
        } else if white_cp <= -800 || white_cp <= -MATE_BOUND {
            win_streak = (win_streak - 1).min(-1);
            draw_streak = 0;
            if win_streak <= -4 {
                wdl = 0.0;
                break;
            }
        } else {
            win_streak = 0;
            if ply >= 40 && white_cp.abs() <= 10 {
                draw_streak = draw_streak.saturating_add(1);
                if draw_streak >= 8 {
                    wdl = 0.5;
                    break;
                }
            } else {
                draw_streak = 0;
            }
        }

        history.push(pos.hash());
        let _ = pos.make_move(res.best_move);
    }

    pending
        .into_iter()
        .map(|(fen, score_cp)| DatagenSample { fen, score_cp, wdl })
        .collect()
}

/// Runs multi-threaded self-play data generation and writes `FEN | cp | wdl` lines to `output`.
pub fn generate_dataset_to_file(config: &DatagenConfig, output: &Path) -> io::Result<DatagenStats> {
    generate_dataset_to_file_with_progress(config, output, None, |_| {})
}

/// Runs multi-threaded self-play data generation, invoking `on_progress` every `report_interval`.
///
/// The heartbeat fires reliably on a dedicated `Condvar::wait_timeout` reporter thread so CI logs
/// continue reporting progress (including `delta_games == 0` if workers ever stall) and exit
/// immediately once all worker threads finish.
pub fn generate_dataset_to_file_with_progress<F>(
    config: &DatagenConfig,
    output: &Path,
    report_interval: Option<Duration>,
    mut on_progress: F,
) -> io::Result<DatagenStats>
where
    F: FnMut(DatagenProgress) + Send,
{
    let file = File::create(output)?;
    let writer = Mutex::new(BufWriter::new(file));
    let next_game = AtomicUsize::new(0);
    let games_done = AtomicUsize::new(0);
    let samples_written = AtomicUsize::new(0);
    let num_threads = config.threads.max(1);
    let start = Instant::now();
    let done_signal = (Mutex::new(false), Condvar::new());

    let eval = NnueEvaluator::default();

    thread::scope(|scope| {
        let reporter = report_interval.map(|interval| {
            let games_done = &games_done;
            let samples_written = &samples_written;
            let done_signal = &done_signal;
            let total_games = config.games;
            scope.spawn(move || {
                let mut last_games = 0usize;
                let mut finished = done_signal.0.lock().expect("done mutex poisoned");
                while !*finished {
                    let (guard, timeout) = done_signal
                        .1
                        .wait_timeout(finished, interval)
                        .expect("done mutex poisoned");
                    finished = guard;
                    if timeout.timed_out() && !*finished {
                        let cur_games = games_done.load(Ordering::Relaxed);
                        let cur_samples = samples_written.load(Ordering::Relaxed);
                        on_progress(DatagenProgress {
                            games_completed: cur_games,
                            delta_games: cur_games.saturating_sub(last_games),
                            total_games,
                            samples_written: cur_samples,
                            elapsed: start.elapsed(),
                        });
                        last_games = cur_games;
                    }
                }
            })
        });

        let mut workers = Vec::with_capacity(num_threads);
        for tid in 0..num_threads {
            let next_game = &next_game;
            let games_done = &games_done;
            let samples_written = &samples_written;
            let writer = &writer;
            let eval = &eval;
            let seed = config
                .seed
                .wrapping_add((tid as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));

            workers.push(scope.spawn(move || {
                let tt = TranspositionTable::with_mb(4);
                let mut heuristics = Some(HistoryTables::new());
                let mut rng = SplitMix64::new(seed);

                loop {
                    let g = next_game.fetch_add(1, Ordering::Relaxed);
                    if g >= config.games {
                        break;
                    }
                    let samples = play_datagen_game(
                        eval,
                        &tt,
                        &mut heuristics,
                        &mut rng,
                        config.nodes_per_move,
                        config.random_plies,
                        config.max_samples_per_game,
                    );
                    if !samples.is_empty() {
                        let mut guard = writer.lock().expect("writer mutex poisoned");
                        for s in &samples {
                            let _ = writeln!(guard, "{}", s.to_line());
                        }
                        samples_written.fetch_add(samples.len(), Ordering::Relaxed);
                    }
                    games_done.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }

        for h in workers {
            h.join().expect("datagen worker panicked");
        }
        {
            let mut finished = done_signal.0.lock().expect("done mutex poisoned");
            *finished = true;
            done_signal.1.notify_all();
        }
        if let Some(rep) = reporter {
            rep.join().expect("datagen reporter panicked");
        }
    });

    let mut guard = writer.into_inner().expect("writer mutex poisoned");
    guard.flush()?;

    Ok(DatagenStats {
        games_completed: games_done.load(Ordering::Relaxed),
        samples_written: samples_written.load(Ordering::Relaxed),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_line_round_trips_and_rejects_malformed() {
        let s = DatagenSample {
            fen: "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1".to_string(),
            score_cp: 32,
            wdl: 1.0,
        };
        let line = s.to_line();
        assert_eq!(DatagenSample::parse_line(&line), Some(s));
        assert_eq!(DatagenSample::parse_line("bad line"), None);
        assert_eq!(DatagenSample::parse_line(" | 10 | 0.5"), None);
        assert_eq!(DatagenSample::parse_line("fen | 10 | 2.0"), None);
    }

    #[test]
    fn generates_small_multithreaded_dataset_file() {
        let tmp = std::env::temp_dir().join("chess_rs_datagen_unit_test.txt");
        let cfg = DatagenConfig {
            games: 4,
            threads: 2,
            nodes_per_move: 1_500,
            random_plies: 6,
            max_samples_per_game: 12,
            seed: 42,
        };
        let stats = generate_dataset_to_file(&cfg, &tmp).expect("datagen should succeed");
        assert_eq!(stats.games_completed, 4);
        assert!(stats.samples_written > 10);

        // Also exercise the periodic progress reporter thread.
        let mut reports = 0usize;
        let pstats = generate_dataset_to_file_with_progress(
            &cfg,
            &tmp,
            Some(Duration::from_millis(1)),
            |p| {
                assert_eq!(p.total_games, 4);
                assert!(p.games_completed <= 4);
                reports += 1;
            },
        )
        .expect("datagen with progress should succeed");
        assert_eq!(pstats.games_completed, 4);
        assert!(reports >= 1);

        let contents = std::fs::read_to_string(&tmp).expect("readable datagen output");
        let parsed: Vec<_> = contents
            .lines()
            .filter_map(DatagenSample::parse_line)
            .collect();
        assert_eq!(parsed.len(), stats.samples_written);
        for s in &parsed {
            assert!(Position::from_fen(&s.fen).is_ok());
            assert!(s.score_cp.abs() < 2000);
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn datagen_handles_terminal_and_adjudicated_positions() {
        let def = DatagenConfig::default();
        assert_eq!(def.games, 1000);
        let eval = NnueEvaluator::default();
        let tt = TranspositionTable::with_mb(1);
        let mut h = Some(HistoryTables::new());

        // Terminal positions return empty sample lists cleanly.
        for fen in [
            "7K/6q1/6k1/8/8/8/8/8 w - - 0 1",
            "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
            "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/R7/4K3 w - - 100 60",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            let s = play_datagen_from_position(pos, Vec::new(), &eval, &tt, &mut h, 500);
            assert!(s.is_empty());
        }

        // Threefold repetition exits immediately with empty samples.
        let rep = Position::startpos();
        let rh = rep.hash();
        let rep_samples = play_datagen_from_position(rep, vec![rh, rh], &eval, &tt, &mut h, 500);
        assert!(rep_samples.is_empty());

        // Decisive material leads trigger both +1.0 and 0.0 adjudication paths.
        let w_win = Position::from_fen("4k3/8/8/3Q4/3R4/8/8/4K3 w - - 0 1").unwrap();
        let _ = play_datagen_from_position(w_win, Vec::new(), &eval, &tt, &mut h, 500);
        let b_win = Position::from_fen("4k3/8/8/3q4/3r4/8/8/4K3 b - - 0 1").unwrap();
        let _ = play_datagen_from_position(b_win, Vec::new(), &eval, &tt, &mut h, 500);

        // Dead-drawn locked-pawn OCB endgame exercises draw-streak adjudication.
        let draw_pos = Position::from_fen("4k3/3p4/3P4/8/8/2b5/2B5/4K3 w - - 0 1").unwrap();
        let _ = play_datagen_from_position(draw_pos, Vec::new(), &eval, &tt, &mut h, 200);
    }
}
