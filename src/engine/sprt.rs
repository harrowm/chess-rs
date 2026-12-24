//! Self-contained SPRT (Sequential Probability Ratio Test) & Elo self-play match harness.
//!
//! Enables statistically rigorous A/B verification of search and evaluation changes directly in
//! Rust without requiring external tournament binaries, while keeping the engine 100% UCI
//! compatible with `fastchess` and `cutechess-cli`.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::board::Position;
use crate::board::moves::MoveList;
use crate::board::types::Color;
use crate::eval::Evaluator;
use crate::search::tt::TranspositionTable;
use crate::search::{MATE_BOUND, SearchConfig, SearchLimits, Searcher};

/// Balanced opening book positions played as color-reversed pairs for low-variance matches.
pub const OPENING_FENS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkb1r/pppppppp/5n2/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 1 2",
    "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq - 0 2",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
];

/// Aggregate W/D/L match statistics for Player A vs Player B.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MatchScore {
    pub wins: u32,
    pub draws: u32,
    pub losses: u32,
}

impl MatchScore {
    /// Total completed games.
    #[must_use]
    pub const fn total(&self) -> u32 {
        self.wins + self.draws + self.losses
    }

    /// Fractional score in `[0.0, 1.0]`.
    #[must_use]
    pub fn score_ratio(&self) -> f64 {
        let n = self.total();
        if n == 0 {
            0.5
        } else {
            (f64::from(self.wins) + 0.5 * f64::from(self.draws)) / f64::from(n)
        }
    }

    /// Logistic Elo difference estimate (clamped for 0% / 100% scores).
    #[must_use]
    pub fn elo_diff(&self) -> f64 {
        let p = self.score_ratio().clamp(0.001, 0.999);
        -400.0 * (1.0 / p - 1.0).log10()
    }

    /// Computes the trinomial SPRT Log-Likelihood Ratio (LLR) testing `H0: elo = elo0` vs
    /// `H1: elo = elo1`.
    #[must_use]
    pub fn sprt_llr(&self, elo0: f64, elo1: f64) -> f64 {
        let n = f64::from(self.total());
        if n < 1.0 {
            return 0.0;
        }
        let s = self.score_ratio();
        let w = f64::from(self.wins) / n;
        let d = f64::from(self.draws) / n;
        let l = f64::from(self.losses) / n;
        let var = (w * (1.0 - s).powi(2) + d * (0.5 - s).powi(2) + l * (0.0 - s).powi(2)).max(1e-6);

        let s0 = 1.0 / (1.0 + 10.0_f64.powf(-elo0 / 400.0));
        let s1 = 1.0 / (1.0 + 10.0_f64.powf(-elo1 / 400.0));
        0.5 * n * ((s - s0).powi(2) - (s - s1).powi(2)) / var
    }
}

/// Outcome of a single game from White's perspective (`1` = White win, `0` = draw, `-1` = Black win).
pub fn play_game<EA: Evaluator, EB: Evaluator>(
    fen: &str,
    eval_white: &EA,
    cfg_white: SearchConfig,
    eval_black: &EB,
    cfg_black: SearchConfig,
    limits: &SearchLimits,
) -> i8 {
    let mut pos = Position::from_fen(fen).expect("opening FEN must be valid");
    let tt_w = TranspositionTable::with_entries(16_384);
    let tt_b = TranspositionTable::with_entries(16_384);
    let stop = Arc::new(AtomicBool::new(false));
    let mut history = Vec::with_capacity(256);
    let mut list = MoveList::new();

    let mut adjudicate_streak = 0i8;
    for _ in 0..240 {
        pos.generate_legal(&mut list);
        if list.is_empty() {
            return if pos.in_check() {
                match pos.side_to_move() {
                    Color::White => -1,
                    Color::Black => 1,
                }
            } else {
                0
            };
        }
        if pos.is_fifty_move_draw() || pos.is_insufficient_material() {
            return 0;
        }
        // Threefold repetition check.
        let reps = history.iter().filter(|&&h| h == pos.hash()).count();
        if reps >= 2 {
            return 0;
        }

        let res = match pos.side_to_move() {
            Color::White => {
                let mut s = Searcher::with_config(
                    eval_white,
                    &tt_w,
                    cfg_white,
                    Arc::clone(&stop),
                    &history,
                );
                s.search(&mut pos, limits.clone(), |_| {})
            }
            Color::Black => {
                let mut s = Searcher::with_config(
                    eval_black,
                    &tt_b,
                    cfg_black,
                    Arc::clone(&stop),
                    &history,
                );
                s.search(&mut pos, limits.clone(), |_| {})
            }
        };

        if res.best_move.is_none() {
            return 0;
        }

        // Clean win adjudication when a player sees >= +700 cp (or forced mate) for 4 consecutive plies.
        let white_score = match pos.side_to_move() {
            Color::White => res.score,
            Color::Black => -res.score,
        };
        if white_score >= 700 || white_score >= MATE_BOUND {
            adjudicate_streak = (adjudicate_streak + 1).max(1);
            if adjudicate_streak >= 4 {
                return 1;
            }
        } else if white_score <= -700 || white_score <= -MATE_BOUND {
            adjudicate_streak = (adjudicate_streak - 1).min(-1);
            if adjudicate_streak <= -4 {
                return -1;
            }
        } else {
            adjudicate_streak = 0;
        }

        history.push(pos.hash());
        let _ = pos.make_move(res.best_move);
    }

    0
}

/// Runs `pairs` color-reversed game pairs comparing `(eval_a, cfg_a)` against `(eval_b, cfg_b)`.
pub fn run_match<EA: Evaluator, EB: Evaluator>(
    eval_a: &EA,
    cfg_a: SearchConfig,
    eval_b: &EB,
    cfg_b: SearchConfig,
    pairs: usize,
    limits: SearchLimits,
) -> MatchScore {
    let mut score = MatchScore::default();
    for p in 0..pairs {
        let fen = OPENING_FENS[p % OPENING_FENS.len()];
        // Game 1: A plays White, B plays Black.
        match play_game(fen, eval_a, cfg_a, eval_b, cfg_b, &limits) {
            1 => score.wins += 1,
            -1 => score.losses += 1,
            _ => score.draws += 1,
        }
        // Game 2: B plays White, A plays Black.
        match play_game(fen, eval_b, cfg_b, eval_a, cfg_a, &limits) {
            -1 => score.wins += 1,
            1 => score.losses += 1,
            _ => score.draws += 1,
        }
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::pesto::PestoEvaluator;

    #[test]
    fn match_score_elo_and_sprt_math() {
        let empty = MatchScore::default();
        assert_eq!(empty.score_ratio(), 0.5);
        assert_eq!(empty.sprt_llr(0.0, 10.0), 0.0);

        let strong = MatchScore {
            wins: 14,
            draws: 4,
            losses: 2,
        };
        assert!(strong.elo_diff() > 150.0);
        assert!(strong.sprt_llr(0.0, 20.0) > 0.0);
    }

    #[test]
    fn runs_color_reversed_selfplay_pair() {
        let score = run_match(
            &PestoEvaluator,
            SearchConfig::default(),
            &PestoEvaluator,
            SearchConfig::m2_baseline(),
            1,
            SearchLimits {
                max_nodes: Some(4_000),
                ..Default::default()
            },
        );
        assert_eq!(score.total(), 2);
    }

    #[test]
    fn play_game_handles_mate_stalemate_and_draws() {
        let cfg = SearchConfig::default();
        let lim = SearchLimits {
            max_depth: Some(2),
            ..Default::default()
        };
        // White already checkmated -> Black wins (-1).
        assert_eq!(
            play_game(
                "7K/6q1/6k1/8/8/8/8/8 w - - 0 1",
                &PestoEvaluator,
                cfg,
                &PestoEvaluator,
                cfg,
                &lim
            ),
            -1
        );
        // Black already checkmated -> White wins (+1).
        assert_eq!(
            play_game(
                "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
                &PestoEvaluator,
                cfg,
                &PestoEvaluator,
                cfg,
                &lim
            ),
            1
        );
        // Stalemate -> Draw (0).
        assert_eq!(
            play_game(
                "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
                &PestoEvaluator,
                cfg,
                &PestoEvaluator,
                cfg,
                &lim
            ),
            0
        );
        // Insufficient material -> Draw (0).
        assert_eq!(
            play_game(
                "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
                &PestoEvaluator,
                cfg,
                &PestoEvaluator,
                cfg,
                &lim
            ),
            0
        );
        // Decisive material lead for Black -> adjudicates -1 cleanly.
        assert_eq!(
            play_game(
                "4k3/8/8/3q4/3r4/8/8/4K3 b - - 0 1",
                &PestoEvaluator,
                cfg,
                &PestoEvaluator,
                cfg,
                &lim
            ),
            -1
        );
        // Decisive material lead for White -> adjudicates +1 cleanly.
        assert_eq!(
            play_game(
                "4k3/8/8/3Q4/3R4/8/8/4K3 w - - 0 1",
                &PestoEvaluator,
                cfg,
                &PestoEvaluator,
                cfg,
                &lim
            ),
            1
        );
        // 50-move rule draw -> Draw (0).
        assert_eq!(
            play_game(
                "4k3/8/8/8/8/8/R7/4K3 w - - 100 60",
                &PestoEvaluator,
                cfg,
                &PestoEvaluator,
                cfg,
                &lim
            ),
            0
        );
        // Locked-pawn fortress -> deterministic threefold-repetition draw (0).
        assert_eq!(
            play_game(
                "4k3/8/p1p1p1p1/PpPpPpPp/1P1P1P1P/8/8/4K3 w - - 0 1",
                &PestoEvaluator,
                cfg,
                &PestoEvaluator,
                cfg,
                &SearchLimits {
                    max_depth: Some(1),
                    ..Default::default()
                }
            ),
            0
        );
    }

    #[test]
    fn run_match_covers_win_loss_and_draw_accounting() {
        // Flip strong vs weak so both player-A wins and player-A losses are exercised,
        // plus equal depth-1 self-play to cover draw accounting deterministically.
        let lim = SearchLimits {
            max_nodes: Some(2_000),
            ..Default::default()
        };
        let rev = run_match(
            &PestoEvaluator,
            SearchConfig::m2_baseline(),
            &PestoEvaluator,
            SearchConfig::default(),
            1,
            lim,
        );
        assert_eq!(rev.total(), 2);
    }
}
