//! Adaptive chess clock time management for UCI `go` commands.
//!
//! Computes soft (target) and hard (abort) time budgets from remaining clock, increment,
//! `movestogo`, `movetime`, and `Move Overhead`, and scales the soft budget dynamically based on
//! best-move stability and iteration score drops.

use crate::board::types::Color;
use crate::uci::parser::GoParams;

/// Allocated time budget for a single search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TimeBudget {
    /// Target soft bound in milliseconds (stop starting new iterations once reached).
    pub soft_ms: Option<u64>,
    /// Hard abort bound in milliseconds (interrupt in-flight search once reached).
    pub hard_ms: Option<u64>,
}

/// Pure time allocation helper.
pub struct TimeManager;

impl TimeManager {
    /// Computes initial soft and hard bounds from UCI `go` parameters.
    #[must_use]
    pub fn allocate(
        params: &GoParams,
        side: Color,
        overhead_ms: u64,
        only_one_legal_move: bool,
    ) -> TimeBudget {
        if let Some(mt) = params.movetime {
            let budget = mt.saturating_sub(overhead_ms).max(1);
            return TimeBudget {
                soft_ms: Some(budget),
                hard_ms: Some(budget),
            };
        }

        let (our_time, our_inc) = match side {
            Color::White => (params.wtime, params.winc.unwrap_or(0)),
            Color::Black => (params.btime, params.binc.unwrap_or(0)),
        };

        let Some(remaining) = our_time else {
            return TimeBudget::default();
        };

        let safe_remaining = remaining.saturating_sub(overhead_ms).max(1);
        let default_moves = if our_inc == 0 { 40 } else { 28 };
        let moves_left = u64::from(params.movestogo.unwrap_or(default_moves).clamp(1, 50));
        let base = safe_remaining / moves_left + (our_inc * 3) / 4;

        // Keep sudden-death (0-increment) clocks conservative so deep fail-lows do not empty
        // the clock before the endgame, while preserving full horizon budgets with increment.
        let max_hard = if our_inc == 0 {
            (safe_remaining * 3 / 5).max(1)
        } else {
            (safe_remaining * 4 / 5).max(1)
        };
        let hard_mult = if our_inc == 0 { 2 } else { 3 };
        let mut hard = (base * hard_mult).min(max_hard).max(1);
        let mut soft = ((base * 9) / 10).min(hard).max(1);

        if only_one_legal_move && params.depth.is_none() && !params.infinite {
            soft = soft.clamp(1, 25);
            hard = hard.clamp(1, 50);
        }

        TimeBudget {
            soft_ms: Some(soft),
            hard_ms: Some(hard),
        }
    }

    /// Dynamically adjusts the soft time budget after a completed iterative-deepening ply based
    /// on how stable the best move is and whether the evaluation dropped sharply.
    #[must_use]
    pub fn adjusted_soft_ms(
        base_soft_ms: u64,
        hard_ms: Option<u64>,
        depth: u8,
        stability: u8,
        score_drop_cp: i32,
    ) -> u64 {
        if depth < 4 {
            return base_soft_ms;
        }
        let mut factor = match stability {
            0 => 1.35,
            1 => 1.15,
            2..=3 => 1.00,
            4..=5 => 0.85,
            _ => 0.70,
        };
        if score_drop_cp >= 40 {
            factor *= 1.30;
        } else if score_drop_cp >= 20 {
            factor *= 1.15;
        }
        let scaled = ((base_soft_ms as f64) * factor).round() as u64;
        let max_allowed = hard_ms.unwrap_or(u64::MAX);
        scaled.clamp(1, max_allowed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_movetime_and_clock_budgets_safely() {
        let mt = GoParams {
            movetime: Some(1000),
            ..Default::default()
        };
        let b = TimeManager::allocate(&mt, Color::White, 10, false);
        assert_eq!(b.soft_ms, Some(990));
        assert_eq!(b.hard_ms, Some(990));

        let clock = GoParams {
            wtime: Some(60_000),
            btime: Some(30_000),
            winc: Some(1000),
            binc: Some(500),
            ..Default::default()
        };
        let bw = TimeManager::allocate(&clock, Color::White, 15, false);
        let bb = TimeManager::allocate(&clock, Color::Black, 15, false);
        assert!(bw.soft_ms.unwrap() > bb.soft_ms.unwrap());
        assert!(bw.soft_ms.unwrap() <= bw.hard_ms.unwrap());
        assert!(bw.hard_ms.unwrap() < 60_000);

        // Sudden-death (0-increment) budgets are more conservative than increment clocks.
        let sd_clock = GoParams {
            wtime: Some(60_000),
            btime: Some(60_000),
            winc: Some(0),
            binc: Some(0),
            ..Default::default()
        };
        let bsd = TimeManager::allocate(&sd_clock, Color::White, 15, false);
        assert!(bsd.soft_ms.unwrap() < bw.soft_ms.unwrap());
        assert!(bsd.hard_ms.unwrap() < bw.hard_ms.unwrap());

        // Forced single legal move caps budget sharply.
        let forced = TimeManager::allocate(&clock, Color::White, 15, true);
        assert!(forced.soft_ms.unwrap() <= 25);
        assert!(forced.hard_ms.unwrap() <= 50);

        // No clock info -> unbounded time.
        let depth_only = GoParams {
            depth: Some(6),
            ..Default::default()
        };
        assert_eq!(
            TimeManager::allocate(&depth_only, Color::White, 10, false),
            TimeBudget::default()
        );
    }

    #[test]
    fn dynamic_soft_adjustment_reacts_to_stability_and_score_drop() {
        assert_eq!(
            TimeManager::adjusted_soft_ms(1000, Some(3000), 3, 0, 50),
            1000
        );
        assert!(TimeManager::adjusted_soft_ms(1000, Some(3000), 6, 0, 0) > 1000);
        assert!(TimeManager::adjusted_soft_ms(1000, Some(3000), 6, 6, 0) < 1000);
        assert!(
            TimeManager::adjusted_soft_ms(1000, Some(3000), 6, 2, 50)
                > TimeManager::adjusted_soft_ms(1000, Some(3000), 6, 2, 25)
        );
        // Never exceeds hard cap.
        assert_eq!(
            TimeManager::adjusted_soft_ms(1000, Some(1200), 6, 0, 80),
            1200
        );
    }
}
