//! Pure-Rust Texel evaluation weight tuner using logistic sigmoid MSE minimization.
//!
//! Optimizes `HceWeights` via coordinate descent against a set of quiet labeled chess positions
//! (`result` in `{0.0, 0.5, 1.0}` from White's perspective).

use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;
use std::thread;

use crate::board::Position;
use crate::engine::datagen::DatagenSample;
use crate::eval::hce::{HceEvaluator, HceWeights};

/// A quiet chess position labeled with its game outcome from White's perspective (`1.0`/`0.5`/`0.0`).
#[derive(Debug, Clone)]
pub struct LabeledPosition {
    pub pos: Position,
    pub result: f64,
}

/// Logistic sigmoid mapping centipawn evaluation (White's view) to expected game score in `(0, 1)`.
#[inline]
#[must_use]
pub fn sigmoid(eval_cp: f64, k: f64) -> f64 {
    1.0 / (1.0 + 10.0_f64.powf(-k * eval_cp / 400.0))
}

/// Computes mean squared error between sigmoid predictions and labeled outcomes.
#[must_use]
pub fn mean_squared_error(dataset: &[LabeledPosition], weights: &HceWeights, k: f64) -> f64 {
    if dataset.is_empty() {
        return 0.0;
    }
    let eval = HceEvaluator::with_weights(weights.clone());
    let mut sum = 0.0f64;
    for sample in dataset {
        let pred = sigmoid(f64::from(eval.evaluate_white_raw(&sample.pos)), k);
        let diff = sample.result - pred;
        sum += diff * diff;
    }
    sum / (dataset.len() as f64)
}

/// Finds the optimal logistic scaling constant `K` minimizing MSE for fixed `weights`.
#[must_use]
pub fn optimize_k(dataset: &[LabeledPosition], weights: &HceWeights) -> f64 {
    let mut low = 0.5f64;
    let mut high = 2.5f64;
    for _ in 0..24 {
        let m1 = low + (high - low) / 3.0;
        let m2 = high - (high - low) / 3.0;
        if mean_squared_error(dataset, weights, m1) < mean_squared_error(dataset, weights, m2) {
            high = m2;
        } else {
            low = m1;
        }
    }
    0.5 * (low + high)
}

/// Loads a `FEN | score_cp | wdl` dataset produced by `datagen`, blending game WDL with
/// sigmoid-mapped search score (`search_blend` in `[0.0, 1.0]`).
pub fn load_dataset_file(
    path: &Path,
    search_blend: f64,
    k: f64,
) -> io::Result<Vec<LabeledPosition>> {
    let file = File::open(path)?;
    let blend = search_blend.clamp(0.0, 1.0);
    let mut out = Vec::new();
    for line in BufReader::new(file).lines() {
        let line = line?;
        if let Some(sample) = DatagenSample::parse_line(&line)
            && let Ok(pos) = Position::from_fen(&sample.fen)
        {
            let target =
                (1.0 - blend) * sample.wdl + blend * sigmoid(f64::from(sample.score_cp), k);
            out.push(LabeledPosition {
                pos,
                result: target,
            });
        }
    }
    Ok(out)
}

/// Multi-threaded mean squared error computation across `threads` workers.
#[must_use]
pub fn mean_squared_error_par(
    dataset: &[LabeledPosition],
    weights: &HceWeights,
    k: f64,
    threads: usize,
) -> f64 {
    if dataset.is_empty() {
        return 0.0;
    }
    let num_threads = threads.max(1).min(dataset.len());
    if num_threads == 1 {
        return mean_squared_error(dataset, weights, k);
    }
    let chunk_size = dataset.len().div_ceil(num_threads);
    let total_err: f64 = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_threads);
        for chunk in dataset.chunks(chunk_size) {
            let w = weights.clone();
            handles.push(scope.spawn(move || {
                let eval = HceEvaluator::with_weights(w);
                let mut sum = 0.0f64;
                for sample in chunk {
                    let pred = sigmoid(f64::from(eval.evaluate_white_raw(&sample.pos)), k);
                    let diff = sample.result - pred;
                    sum += diff * diff;
                }
                sum
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    total_err / (dataset.len() as f64)
}

/// Multi-threaded multi-step coordinate-descent Texel tuner with decaying step sizes.
#[must_use]
pub fn tune_weights_par(
    dataset: &[LabeledPosition],
    initial: &HceWeights,
    k: f64,
    epochs_per_step: usize,
    steps: &[i32],
    threads: usize,
) -> (HceWeights, f64) {
    let mut params = initial.to_vec();
    let mut best_mse = mean_squared_error_par(dataset, initial, k, threads);

    for &step in steps {
        for _ in 0..epochs_per_step {
            let mut improved = false;
            for i in 0..params.len() {
                let orig = params[i];

                params[i] = orig + step;
                let cand_plus = HceWeights::from_vec(&params);
                let mse_plus = mean_squared_error_par(dataset, &cand_plus, k, threads);
                if mse_plus + 1e-12 < best_mse {
                    best_mse = mse_plus;
                    improved = true;
                    continue;
                }

                params[i] = orig - step;
                let cand_minus = HceWeights::from_vec(&params);
                let mse_minus = mean_squared_error_par(dataset, &cand_minus, k, threads);
                if mse_minus + 1e-12 < best_mse {
                    best_mse = mse_minus;
                    improved = true;
                    continue;
                }

                params[i] = orig;
            }
            if !improved {
                break;
            }
        }
    }

    (HceWeights::from_vec(&params), best_mse)
}

/// Runs coordinate-descent Texel tuning over `HceWeights`, returning `(tuned_weights, final_mse)`.
#[must_use]
pub fn tune_weights(
    dataset: &[LabeledPosition],
    initial: &HceWeights,
    k: f64,
    epochs: usize,
    step: i32,
) -> (HceWeights, f64) {
    let mut params = initial.to_vec();
    let mut best_mse = mean_squared_error(dataset, initial, k);

    for _ in 0..epochs {
        let mut improved = false;
        for i in 0..params.len() {
            let orig = params[i];

            params[i] = orig + step;
            let cand_plus = HceWeights::from_vec(&params);
            let mse_plus = mean_squared_error(dataset, &cand_plus, k);
            if mse_plus + 1e-12 < best_mse {
                best_mse = mse_plus;
                improved = true;
                continue;
            }

            params[i] = orig - step;
            let cand_minus = HceWeights::from_vec(&params);
            let mse_minus = mean_squared_error(dataset, &cand_minus, k);
            if mse_minus + 1e-12 < best_mse {
                best_mse = mse_minus;
                improved = true;
                continue;
            }

            params[i] = orig;
        }
        if !improved {
            break;
        }
    }

    (HceWeights::from_vec(&params), best_mse)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::Score;

    #[test]
    fn sigmoid_and_empty_dataset() {
        assert!((sigmoid(0.0, 1.0) - 0.5).abs() < 1e-9);
        assert!(sigmoid(400.0, 1.0) > 0.9);
        assert!(sigmoid(-400.0, 1.0) < 0.1);
        assert_eq!(mean_squared_error(&[], &HceWeights::default(), 1.0), 0.0);
    }

    #[test]
    fn texel_tuner_reduces_mse_on_labeled_positions() {
        let dataset = vec![
            LabeledPosition {
                pos: Position::startpos(),
                result: 0.5,
            },
            LabeledPosition {
                pos: Position::from_fen("4k3/8/8/8/3P4/8/4B3/2B1K3 w - - 0 1").unwrap(),
                result: 1.0,
            },
            LabeledPosition {
                pos: Position::from_fen("4k3/2b1b3/8/3p4/8/8/8/4K3 b - - 0 1").unwrap(),
                result: 0.0,
            },
            LabeledPosition {
                pos: Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1").unwrap(),
                result: 1.0,
            },
        ];

        // Start from perturbed weights and verify tuner improves MSE.
        let perturbed = HceWeights {
            bishop_pair: Score::new(-50, -50),
            ..HceWeights::default()
        };
        let k = optimize_k(&dataset, &perturbed);
        assert!((0.5..=2.5).contains(&k));

        let mse_before = mean_squared_error(&dataset, &perturbed, k);
        let (_tuned, mse_after) = tune_weights(&dataset, &perturbed, k, 2, 10);
        assert!(mse_after <= mse_before);

        // Empty dataset converges immediately on epoch 0 (`!improved` early break).
        let (_, empty_mse) = tune_weights(&[], &HceWeights::default(), 1.0, 2, 10);
        assert_eq!(empty_mse, 0.0);
        assert_eq!(
            mean_squared_error_par(&[], &HceWeights::default(), 1.0, 2),
            0.0
        );

        // Parallel multi-step tuner and file loader round-trip.
        let tmp = std::env::temp_dir().join("chess_rs_texel_unit_test.txt");
        std::fs::write(
            &tmp,
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 0 | 0.5\n\
             4k3/8/8/8/3P4/8/4B3/2B1K3 w - - 0 1 | 350 | 1.0\n\
             4k3/2b1b3/8/3p4/8/8/8/4K3 b - - 0 1 | -350 | 0.0\n\
             6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1 | 500 | 1.0\n",
        )
        .unwrap();
        let loaded = load_dataset_file(&tmp, 0.5, 1.0).expect("dataset should load");
        assert_eq!(loaded.len(), 4);
        let mse_par_1 = mean_squared_error_par(&loaded, &perturbed, k, 1);
        let mse_par_before = mean_squared_error_par(&loaded, &perturbed, k, 2);
        assert!((mse_par_1 - mse_par_before).abs() < 1e-12);
        let (_tuned_par, mse_par_after) = tune_weights_par(&loaded, &perturbed, k, 2, &[10, 4], 2);
        assert!(mse_par_after <= mse_par_before);
        let (_, empty_par_mse) = tune_weights_par(&[], &HceWeights::default(), 1.0, 2, &[4], 2);
        assert_eq!(empty_par_mse, 0.0);
        let _ = std::fs::remove_file(&tmp);
    }
}
