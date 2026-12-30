//! Tunable search constants and precomputed Late Move Reduction (LMR) lookup table.

use std::sync::LazyLock;

/// Reverse Futility Pruning (static null move) parameters.
pub const RFP_MAX_DEPTH: u8 = 6;
pub const RFP_MARGIN_PER_DEPTH: i32 = 90;

/// Razoring margins indexed by depth `0..=1`.
pub const RAZOR_MAX_DEPTH: u8 = 1;
pub const RAZOR_MARGIN: [i32; 2] = [0, 350];

/// Null Move Pruning minimum depth.
pub const NMP_MIN_DEPTH: u8 = 3;

/// Internal Iterative Reductions minimum depth when TT move is missing.
pub const IIR_MIN_DEPTH: u8 = 4;

/// Futility pruning parameters for quiet moves.
pub const FUTILITY_MAX_DEPTH: u8 = 5;
pub const FUTILITY_BASE: i32 = 100;
pub const FUTILITY_PER_DEPTH: i32 = 110;

/// Main-search SEE pruning parameters (captures & quiet moves).
pub const SEE_PRUNE_MAX_DEPTH: u8 = 4;
pub const SEE_CAPTURE_MARGIN_PER_DEPTH: i32 = 100;
pub const SEE_QUIET_MARGIN_SQ: i32 = 20;

/// Late Move Pruning thresholds by depth `0..=5`.
pub const LMP_MAX_DEPTH: u8 = 5;

/// Singular extension minimum depth and beta margin per depth ply.
pub const SINGULAR_MIN_DEPTH: u8 = 6;
pub const SINGULAR_MARGIN_PER_DEPTH: i32 = 2;

/// ProbCut minimum depth and beta margin (centipawns).
pub const PROBCUT_MIN_DEPTH: u8 = 5;
pub const PROBCUT_MARGIN: i32 = 200;

/// History leaf pruning thresholds for quiet moves at shallow depths.
pub const HISTORY_PRUNE_MAX_DEPTH: u8 = 3;
pub const HISTORY_PRUNE_MARGIN: i32 = -2048;

/// Fixed-point scale factor (`1024` = 1.0 ply) for fractional LMR calculations.
pub const LMR_SCALE: i32 = 1024;

/// Precomputed fractional LMR base reduction table (`1/1024` plies) indexed by
/// `[depth.min(63)][move_index.min(63)]`.
static LMR_TABLE: LazyLock<[[i16; 64]; 64]> = LazyLock::new(|| {
    let mut table = [[0i16; 64]; 64];
    for (d, row) in table.iter_mut().enumerate().skip(1) {
        for (m, cell) in row.iter_mut().enumerate().skip(1) {
            let r = 0.50 + (d as f64).ln() * (m as f64).ln() / 2.50;
            *cell = (r.clamp(0.0, 12.0) * f64::from(LMR_SCALE)) as i16;
        }
    }
    table
});

/// Returns the fractional base LMR reduction in `1/1024`-ply units for `depth` and 1-based
/// `move_number`.
#[inline]
#[must_use]
pub fn lmr_reduction_scaled(depth: u8, move_number: usize) -> i32 {
    i32::from(LMR_TABLE[usize::from(depth).min(63)][move_number.min(63)])
}

/// Returns the integer base LMR reduction (whole plies) for `depth` and 1-based `move_number`.
#[inline]
#[must_use]
pub fn lmr_reduction(depth: u8, move_number: usize) -> i32 {
    lmr_reduction_scaled(depth, move_number) / LMR_SCALE
}

/// Returns the quiet-move count threshold for Late Move Pruning at `depth`.
#[inline]
#[must_use]
pub const fn lmp_threshold(depth: u8, improving: bool) -> usize {
    let d = depth as usize;
    let base = 3 + d * d;
    if improving { base } else { base / 2 + 1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lmr_table_is_monotonic_with_depth_and_move_index() {
        assert_eq!(lmr_reduction(0, 1), 0);
        assert!(lmr_reduction(8, 12) >= lmr_reduction(4, 4));
        assert!(lmr_reduction(10, 20) >= lmr_reduction(10, 3));
        assert!(lmp_threshold(3, true) > lmp_threshold(3, false));
        assert!(lmp_threshold(4, true) > lmp_threshold(2, true));
    }
}
