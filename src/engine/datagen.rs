//! Multi-threaded self-play data generator producing quiet `(FEN | score_cp | wdl)` samples.
//!
//! Output files feed directly into both Stage 2 Texel HCE tuning (`eval::texel`) and future
//! Stage 3 NNUE training (`eval::nnue`), with zero external crate dependencies.

use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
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
use crate::search::see::see_ge;
use crate::search::tt::TranspositionTable;
use crate::search::{MATE_BOUND, SearchConfig, SearchLimits, Searcher};

/// Maximum consecutive opening-shuffle retries when rejecting lopsided openings.
const MAX_OPENING_RETRIES: usize = 8;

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
    /// Optional `.epd`/`.fen` opening book path (defaults to `startpos` when `None`).
    pub opening_book: Option<PathBuf>,
    /// Discard randomized openings whose initial search score exceeds `|cp| > opening_max_cp`
    /// (`0` disables opening exit filtering).
    pub opening_max_cp: i32,
    /// Discard recorded positions whose search score satisfies `|cp| >= max_score_cp`.
    pub max_score_cp: i32,
    /// Discard recorded positions where any legal capture/promotion has `SEE >= max_capture_see`
    /// centipawns (`0` disables hanging-capture filtering).
    pub max_capture_see: i32,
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
            opening_book: None,
            opening_max_cp: 350,
            max_score_cp: 1200,
            max_capture_see: 100,
        }
    }
}

/// Summary statistics returned after a datagen run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatagenStats {
    pub games_completed: usize,
    pub samples_written: usize,
    /// Randomized openings rejected for exceeding `opening_max_cp` before playing out the game.
    pub openings_rejected: usize,
    /// Quiet-best-move positions discarded because a legal capture/promotion had `SEE >= max_capture_see`.
    pub samples_filtered_tactical: usize,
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

/// Compact per-game quality filter thresholds.
#[derive(Debug, Clone, Copy)]
struct FilterParams {
    nodes_per_move: u64,
    random_plies: usize,
    max_samples_per_game: usize,
    opening_max_cp: i32,
    max_score_cp: i32,
    max_capture_see: i32,
}

impl FilterParams {
    const fn from_config(cfg: &DatagenConfig) -> Self {
        Self {
            nodes_per_move: cfg.nodes_per_move,
            random_plies: cfg.random_plies,
            max_samples_per_game: cfg.max_samples_per_game,
            opening_max_cp: cfg.opening_max_cp,
            max_score_cp: cfg.max_score_cp,
            max_capture_see: cfg.max_capture_see,
        }
    }
}

/// Outcome of attempting to play a single self-play game from an opening position.
enum GameOutcome {
    /// Opening failed the `opening_max_cp` balance check; caller should resample a fresh opening.
    OpeningRejected,
    /// Game completed with filtered quiet samples and count of tactically unstable skips.
    Completed {
        samples: Vec<DatagenSample>,
        tactical_filtered: usize,
    },
}

/// Loads starting positions from an `.epd` or `.fen` file (one position per line).
///
/// Blank lines and `#` comments are ignored. Standard 4-field EPD lines (with optional `;` opcodes)
/// are automatically normalized with `" 0 1"` halfmove/fullmove counters before parsing.
pub fn load_opening_book(path: &Path) -> io::Result<Vec<Position>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut positions = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        // Strip EPD opcodes after ';' if present, then keep either 6 FEN fields or 4 EPD fields.
        let body = trimmed.split(';').next().unwrap_or("").trim();
        let fields: Vec<&str> = body.split_whitespace().collect();
        let fen = if fields.len() >= 6
            && fields[4].parse::<u16>().is_ok()
            && fields[5].parse::<u16>().is_ok()
        {
            fields[..6].join(" ")
        } else if fields.len() >= 4 {
            format!(
                "{} {} {} {} 0 1",
                fields[0], fields[1], fields[2], fields[3]
            )
        } else {
            continue;
        };
        if let Ok(pos) = Position::from_fen(&fen) {
            positions.push(pos);
        }
    }
    if positions.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("no valid EPD/FEN positions found in {}", path.display()),
        ));
    }
    Ok(positions)
}

/// Returns `true` if `pos` has any legal capture or promotion with `SEE >= min_see_cp`.
///
/// Even when the best move is quiet (e.g. a counter-attack or desperado), a large winning capture
/// sitting on the board signals tactical instability that adds noise to quiet NNUE labels.
#[inline]
fn has_winning_capture(pos: &Position, list: &MoveList, min_see_cp: i32) -> bool {
    if min_see_cp <= 0 {
        return false;
    }
    list.as_slice()
        .iter()
        .any(|&mv| (mv.is_capture() || mv.is_promotion()) && see_ge(pos, mv, min_see_cp))
}

/// Plays a single randomized self-play game and returns `(samples, openings_rejected, tactical_filtered)`.
fn play_datagen_game<E: Evaluator>(
    eval: &E,
    tt: &TranspositionTable,
    heuristics: &mut Option<HistoryTables>,
    rng: &mut SplitMix64,
    book: Option<&[Position]>,
    params: FilterParams,
) -> (Vec<DatagenSample>, usize, usize) {
    let mut openings_rejected = 0usize;
    let mut list = MoveList::new();

    for attempt in 0..=MAX_OPENING_RETRIES {
        let mut pos = match book {
            Some(positions) if !positions.is_empty() => {
                let idx = (rng.next_u64() as usize) % positions.len();
                positions[idx].clone()
            }
            _ => Position::startpos(),
        };
        let mut history = Vec::with_capacity(256);

        // Play `random_plies` random legal moves to diversify openings.
        let mut aborted_early = false;
        for _ in 0..params.random_plies {
            pos.generate_legal(&mut list);
            if list.is_empty() {
                aborted_early = true;
                break;
            }
            let idx = (rng.next_u64() as usize) % list.len();
            let mv = list.as_slice()[idx];
            history.push(pos.hash());
            let _ = pos.make_move(mv);
        }
        if aborted_early {
            openings_rejected += 1;
            continue;
        }

        // On the final retry, disable opening rejection so workers always make forward progress.
        let mut effective = params;
        if attempt == MAX_OPENING_RETRIES {
            effective.opening_max_cp = 0;
        }

        match play_datagen_from_position(pos, history, eval, tt, heuristics, effective) {
            GameOutcome::OpeningRejected => {
                openings_rejected += 1;
            }
            GameOutcome::Completed {
                mut samples,
                tactical_filtered,
            } => {
                if params.max_samples_per_game > 0 && samples.len() > params.max_samples_per_game {
                    let len = samples.len();
                    let mut thinned = Vec::with_capacity(params.max_samples_per_game);
                    for i in 0..params.max_samples_per_game {
                        let pick = (i * len) / params.max_samples_per_game;
                        thinned.push(samples[pick].clone());
                    }
                    samples = thinned;
                }
                return (samples, openings_rejected, tactical_filtered);
            }
        }
    }

    (Vec::new(), openings_rejected, 0)
}

/// Continues a self-play game from `pos`, returning filtered quiet samples labeled with the outcome.
fn play_datagen_from_position<E: Evaluator>(
    mut pos: Position,
    mut history: Vec<u64>,
    eval: &E,
    tt: &TranspositionTable,
    heuristics: &mut Option<HistoryTables>,
    params: FilterParams,
) -> GameOutcome {
    let mut list = MoveList::new();
    tt.clear();
    if let Some(h) = heuristics.as_mut() {
        h.clear();
    }

    let stop = Arc::new(AtomicBool::new(false));
    let limits = SearchLimits {
        max_nodes: Some(params.nodes_per_move),
        ..Default::default()
    };

    let mut pending: Vec<(String, i32)> = Vec::with_capacity(96);
    let mut tactical_filtered = 0usize;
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

        // Reject busted/lopsided randomized openings immediately on ply 0.
        if ply == 0 && params.opening_max_cp > 0 && white_cp.abs() > params.opening_max_cp {
            return GameOutcome::OpeningRejected;
        }

        // Record only quiet, non-check, non-extreme, tactically stable positions past the opening.
        let is_quiet = !res.best_move.is_capture() && !res.best_move.is_promotion();
        if ply >= 2 && !pos.in_check() && is_quiet && white_cp.abs() < params.max_score_cp {
            if has_winning_capture(&pos, &list, params.max_capture_see) {
                tactical_filtered += 1;
            } else {
                pending.push((pos.to_fen(), white_cp));
            }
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

    GameOutcome::Completed {
        samples: pending
            .into_iter()
            .map(|(fen, score_cp)| DatagenSample { fen, score_cp, wdl })
            .collect(),
        tactical_filtered,
    }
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
    let book = match config.opening_book.as_deref() {
        Some(path) => Some(load_opening_book(path)?),
        None => None,
    };
    let file = File::create(output)?;
    let writer = Mutex::new(BufWriter::new(file));
    let next_game = AtomicUsize::new(0);
    let games_done = AtomicUsize::new(0);
    let samples_written = AtomicUsize::new(0);
    let openings_rejected = AtomicUsize::new(0);
    let samples_filtered_tactical = AtomicUsize::new(0);
    let num_threads = config.threads.max(1);
    let params = FilterParams::from_config(config);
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
            let openings_rejected = &openings_rejected;
            let samples_filtered_tactical = &samples_filtered_tactical;
            let writer = &writer;
            let eval = &eval;
            let book_slice = book.as_deref();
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
                    let (samples, rejected, tactical) =
                        play_datagen_game(eval, &tt, &mut heuristics, &mut rng, book_slice, params);
                    if rejected > 0 {
                        openings_rejected.fetch_add(rejected, Ordering::Relaxed);
                    }
                    if tactical > 0 {
                        samples_filtered_tactical.fetch_add(tactical, Ordering::Relaxed);
                    }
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
        openings_rejected: openings_rejected.load(Ordering::Relaxed),
        samples_filtered_tactical: samples_filtered_tactical.load(Ordering::Relaxed),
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
            ..Default::default()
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
            assert!(s.score_cp.abs() < cfg.max_score_cp);
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn filters_hanging_captures_and_lopsided_openings() {
        // Position with a free black queen hanging to White's rook on d1 -> d8 (SEE >= +900).
        let hanging = Position::from_fen("3q2k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1").unwrap();
        let mut list = MoveList::new();
        hanging.generate_legal(&mut list);
        assert!(has_winning_capture(&hanging, &list, 100));
        assert!(!has_winning_capture(&hanging, &list, 0));

        // Quiet starting position has no winning captures.
        let start = Position::startpos();
        start.generate_legal(&mut list);
        assert!(!has_winning_capture(&start, &list, 100));

        // Opening exit filter rejects decisively lopsided positions on ply 0.
        let eval = NnueEvaluator::default();
        let tt = TranspositionTable::with_mb(1);
        let mut h = Some(HistoryTables::new());
        let lopsided = Position::from_fen("4k3/8/8/3Q4/3R4/8/8/4K3 w - - 0 1").unwrap();
        let strict = FilterParams {
            nodes_per_move: 500,
            random_plies: 0,
            max_samples_per_game: 12,
            opening_max_cp: 350,
            max_score_cp: 1200,
            max_capture_see: 100,
        };
        assert!(matches!(
            play_datagen_from_position(lopsided, Vec::new(), &eval, &tt, &mut h, strict),
            GameOutcome::OpeningRejected
        ));
    }

    #[test]
    fn loads_epd_and_fen_opening_book_and_runs_datagen() {
        let book_path = std::env::temp_dir().join("chess_rs_datagen_book_test.epd");
        let empty_path = std::env::temp_dir().join("chess_rs_datagen_empty_book.epd");
        let out_path = std::env::temp_dir().join("chess_rs_datagen_book_out.txt");
        let book_contents = "\
# Comment line
rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - bm c5; id \"Sicilian\";
rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2
invalid short
";
        std::fs::write(&book_path, book_contents).expect("write book");
        std::fs::write(&empty_path, "# only comments\n\n").expect("write empty book");

        let loaded = load_opening_book(&book_path).expect("book should load");
        assert_eq!(loaded.len(), 2);
        assert!(load_opening_book(&empty_path).is_err());

        let cfg = DatagenConfig {
            games: 2,
            threads: 1,
            nodes_per_move: 1_000,
            random_plies: 2,
            max_samples_per_game: 8,
            seed: 7,
            opening_book: Some(book_path.clone()),
            ..Default::default()
        };
        let stats = generate_dataset_to_file(&cfg, &out_path).expect("book datagen should succeed");
        assert_eq!(stats.games_completed, 2);

        // Also cover opening-rejection retry fallback and terminal-position early abort.
        let retry_book = std::env::temp_dir().join("chess_rs_datagen_retry_book.epd");
        std::fs::write(&retry_book, "4k3/8/8/3Q4/3R4/8/8/4K3 w - - 0 1\n").expect("write retry");
        let retry_cfg = DatagenConfig {
            games: 1,
            threads: 1,
            nodes_per_move: 300,
            random_plies: 0,
            max_samples_per_game: 4,
            seed: 1,
            opening_book: Some(retry_book.clone()),
            opening_max_cp: 350,
            max_score_cp: 1200,
            max_capture_see: 100,
        };
        let rstats =
            generate_dataset_to_file(&retry_cfg, &out_path).expect("retry datagen should finish");
        assert_eq!(rstats.games_completed, 1);
        assert_eq!(rstats.openings_rejected, MAX_OPENING_RETRIES);

        let mate_book = std::env::temp_dir().join("chess_rs_datagen_mate_book.epd");
        std::fs::write(&mate_book, "7K/6q1/6k1/8/8/8/8/8 w - - 0 1\n").expect("write mate");
        let mate_cfg = DatagenConfig {
            games: 1,
            threads: 1,
            nodes_per_move: 200,
            random_plies: 1,
            max_samples_per_game: 4,
            seed: 1,
            opening_book: Some(mate_book.clone()),
            ..Default::default()
        };
        let mstats =
            generate_dataset_to_file(&mate_cfg, &out_path).expect("mate book should finish");
        assert_eq!(mstats.games_completed, 1);
        assert_eq!(mstats.samples_written, 0);

        let _ = std::fs::remove_file(&book_path);
        let _ = std::fs::remove_file(&empty_path);
        let _ = std::fs::remove_file(&retry_book);
        let _ = std::fs::remove_file(&mate_book);
        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn datagen_handles_terminal_and_adjudicated_positions() {
        let def = DatagenConfig::default();
        assert_eq!(def.games, 1000);
        assert_eq!(def.opening_max_cp, 350);
        assert_eq!(def.max_score_cp, 1200);
        assert_eq!(def.max_capture_see, 100);
        let eval = NnueEvaluator::default();
        let tt = TranspositionTable::with_mb(1);
        let mut h = Some(HistoryTables::new());
        let params = FilterParams {
            nodes_per_move: 500,
            random_plies: 0,
            max_samples_per_game: 12,
            opening_max_cp: 0,
            max_score_cp: 1200,
            max_capture_see: 100,
        };

        // Terminal positions return empty sample lists cleanly.
        for fen in [
            "7K/6q1/6k1/8/8/8/8/8 w - - 0 1",
            "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
            "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/R7/4K3 w - - 100 60",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            match play_datagen_from_position(pos, Vec::new(), &eval, &tt, &mut h, params) {
                GameOutcome::Completed { samples, .. } => assert!(samples.is_empty()),
                GameOutcome::OpeningRejected => panic!("unexpected opening rejection"),
            }
        }

        // Threefold repetition exits immediately with empty samples.
        let rep = Position::startpos();
        let rh = rep.hash();
        match play_datagen_from_position(rep, vec![rh, rh], &eval, &tt, &mut h, params) {
            GameOutcome::Completed { samples, .. } => assert!(samples.is_empty()),
            GameOutcome::OpeningRejected => panic!("unexpected opening rejection"),
        }

        // Decisive material leads trigger both +1.0 and 0.0 adjudication paths.
        let w_win = Position::from_fen("4k3/8/8/3Q4/3R4/8/8/4K3 w - - 0 1").unwrap();
        let _ = play_datagen_from_position(w_win, Vec::new(), &eval, &tt, &mut h, params);
        let b_win = Position::from_fen("4k3/8/8/3q4/3r4/8/8/4K3 b - - 0 1").unwrap();
        let _ = play_datagen_from_position(b_win, Vec::new(), &eval, &tt, &mut h, params);

        // Dead-drawn locked-pawn OCB endgame exercises draw-streak adjudication.
        let draw_pos = Position::from_fen("4k3/3p4/3P4/8/8/2b5/2B5/4K3 w - - 0 1").unwrap();
        let draw_params = FilterParams {
            nodes_per_move: 200,
            ..params
        };
        let _ = play_datagen_from_position(draw_pos, Vec::new(), &eval, &tt, &mut h, draw_params);
    }
}
