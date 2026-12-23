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
use crate::eval::MAX_PHASE;
use crate::eval::hce::{HceEvaluator, HceTrace, HceWeights, JOINT_PARAM_SLOTS};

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

/// Joint analytical Adam Texel tuner over all 818 PST + HCE parameters (`JOINT_PARAM_SLOTS * 2`),
/// with L2 regularization toward `initial` to preserve centipawn scale and prevent rare-square drift.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn tune_joint_adam(
    dataset: &[LabeledPosition],
    initial: &HceWeights,
    k: f64,
    epochs: usize,
    lr: f64,
    l2_lambda: f64,
    threads: usize,
) -> (HceWeights, f64) {
    if dataset.is_empty() {
        return (initial.clone(), 0.0);
    }
    let num_threads = threads.max(1).min(dataset.len());
    let chunk_size = dataset.len().div_ceil(num_threads);

    // Pre-extract sparse linear feature traces in parallel once.
    let traces: Vec<(HceTrace, f64)> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_threads);
        for chunk in dataset.chunks(chunk_size) {
            let init_w = initial.clone();
            handles.push(scope.spawn(move || {
                let eval = HceEvaluator::with_weights(init_w);
                chunk
                    .iter()
                    .map(|s| (eval.extract_trace(&s.pos), s.result))
                    .collect::<Vec<_>>()
            }));
        }
        let mut all = Vec::with_capacity(dataset.len());
        for h in handles {
            all.extend(h.join().unwrap());
        }
        all
    });

    let (init_mg, init_eg) = initial.to_joint_arrays();
    let mut mg = init_mg;
    let mut eg = init_eg;
    let mut m_mg = [0.0f64; JOINT_PARAM_SLOTS];
    let mut v_mg = [0.0f64; JOINT_PARAM_SLOTS];
    let mut m_eg = [0.0f64; JOINT_PARAM_SLOTS];
    let mut v_eg = [0.0f64; JOINT_PARAM_SLOTS];

    let beta1 = 0.9f64;
    let beta2 = 0.999f64;
    let eps = 1e-8f64;
    let k_scale = k * 10.0_f64.ln() / 400.0;
    let n = traces.len() as f64;
    let max_phase_f = f64::from(MAX_PHASE);
    let mut last_mse = 0.0f64;

    for epoch in 1..=epochs {
        let trace_chunk = traces.len().div_ceil(num_threads);
        let (sum_sq, g_mg, g_eg) = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(num_threads);
            let mg_ref = &mg;
            let eg_ref = &eg;
            for chunk in traces.chunks(trace_chunk) {
                handles.push(scope.spawn(move || {
                    let mut local_sq = 0.0f64;
                    let mut lg_mg = [0.0f64; JOINT_PARAM_SLOTS];
                    let mut lg_eg = [0.0f64; JOINT_PARAM_SLOTS];
                    for (tr, target) in chunk {
                        let eval_cp = tr.evaluate(mg_ref, eg_ref);
                        let pred = sigmoid(eval_cp, k);
                        let diff = pred - target;
                        local_sq += diff * diff;
                        let d_eval = 2.0
                            * diff
                            * pred
                            * (1.0 - pred)
                            * k_scale
                            * tr.scale_pre
                            * tr.scale_post;
                        let p = f64::from(tr.phase) / max_phase_f;
                        let d_mg = d_eval * p;
                        let d_eg = d_eval * (1.0 - p);
                        for &(slot, mc, ec) in &tr.terms {
                            let idx = usize::from(slot);
                            lg_mg[idx] += d_mg * f64::from(mc);
                            lg_eg[idx] += d_eg * f64::from(ec);
                        }
                    }
                    (local_sq, lg_mg, lg_eg)
                }));
            }
            let mut total_sq = 0.0f64;
            let mut acc_mg = [0.0f64; JOINT_PARAM_SLOTS];
            let mut acc_eg = [0.0f64; JOINT_PARAM_SLOTS];
            for h in handles {
                let (sq, lmg, leg) = h.join().unwrap();
                total_sq += sq;
                for i in 0..JOINT_PARAM_SLOTS {
                    acc_mg[i] += lmg[i];
                    acc_eg[i] += leg[i];
                }
            }
            (total_sq, acc_mg, acc_eg)
        });
        last_mse = sum_sq / n;

        let t = epoch as i32;
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);
        // Gentle cosine-style learning-rate decay over the training run.
        let step_lr = lr * (1.0 - 0.7 * (epoch as f64) / (epochs.max(1) as f64));

        for i in 0..JOINT_PARAM_SLOTS {
            // Keep impossible pawn rank-1 and rank-8 PST slots fixed at zero.
            if i < 8 || (56..64).contains(&i) {
                continue;
            }
            let grad_m = g_mg[i] / n + l2_lambda * (mg[i] - init_mg[i]);
            let grad_e = g_eg[i] / n + l2_lambda * (eg[i] - init_eg[i]);

            m_mg[i] = beta1 * m_mg[i] + (1.0 - beta1) * grad_m;
            v_mg[i] = beta2 * v_mg[i] + (1.0 - beta2) * grad_m * grad_m;
            mg[i] -= step_lr * (m_mg[i] / bc1) / ((v_mg[i] / bc2).sqrt() + eps);

            m_eg[i] = beta1 * m_eg[i] + (1.0 - beta1) * grad_e;
            v_eg[i] = beta2 * v_eg[i] + (1.0 - beta2) * grad_e * grad_e;
            eg[i] -= step_lr * (m_eg[i] / bc1) / ((v_eg[i] / bc2).sqrt() + eps);
        }
    }

    let tuned = HceWeights::from_joint_arrays(&mg, &eg, initial.tempo);
    (tuned, last_mse)
}

/// Formats `HceWeights` (including its 6x64 PST table) as clean Rust source code.
#[must_use]
pub fn format_rust_weights(w: &HceWeights) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(16_384);
    let _ = writeln!(out, "pub const TUNED_PST: [[Score; 64]; 6] = [");
    for piece_tbl in &w.pst {
        let _ = writeln!(out, "    [");
        for row in piece_tbl.chunks(4) {
            let _ = write!(out, "        ");
            for s in row {
                let _ = write!(out, "Score::new({}, {}), ", s.mg(), s.eg());
            }
            let _ = writeln!(out);
        }
        let _ = writeln!(out, "    ],");
    }
    let _ = writeln!(out, "];");
    let _ = writeln!(
        out,
        "// Scalar HCE weights:\n\
         // doubled_pawn: Score::new({}, {}),\n\
         // isolated_pawn: Score::new({}, {}),\n\
         // connected_pawn: Score::new({}, {}),\n\
         // passed_pawn: [0, ({},{}), ({},{}), ({},{}), ({},{}), ({},{}), ({},{}), 0],\n\
         // passer_unblocked_eg: {},\n\
         // passer_connected: Score::new({}, {}),\n\
         // rook_behind_passer: Score::new({}, {}),\n\
         // enemy_rook_behind_passer: Score::new({}, {}),\n\
         // knight_mobility: Score::new({}, {}),\n\
         // bishop_mobility: Score::new({}, {}),\n\
         // rook_mobility: Score::new({}, {}),\n\
         // queen_mobility: Score::new({}, {}),\n\
         // bishop_pair: Score::new({}, {}),\n\
         // rook_open_file: Score::new({}, {}),\n\
         // rook_semi_open_file: Score::new({}, {}),\n\
         // rook_on_seventh: Score::new({}, {}),\n\
         // knight_outpost: Score::new({}, {}),\n\
         // king_shield_close: {}, king_shield_far: {}, king_open_file_penalty: {}, tempo: {}",
        w.doubled_pawn.mg(),
        w.doubled_pawn.eg(),
        w.isolated_pawn.mg(),
        w.isolated_pawn.eg(),
        w.connected_pawn.mg(),
        w.connected_pawn.eg(),
        w.passed_pawn[1].mg(),
        w.passed_pawn[1].eg(),
        w.passed_pawn[2].mg(),
        w.passed_pawn[2].eg(),
        w.passed_pawn[3].mg(),
        w.passed_pawn[3].eg(),
        w.passed_pawn[4].mg(),
        w.passed_pawn[4].eg(),
        w.passed_pawn[5].mg(),
        w.passed_pawn[5].eg(),
        w.passed_pawn[6].mg(),
        w.passed_pawn[6].eg(),
        w.passer_unblocked_eg,
        w.passer_connected.mg(),
        w.passer_connected.eg(),
        w.rook_behind_passer.mg(),
        w.rook_behind_passer.eg(),
        w.enemy_rook_behind_passer.mg(),
        w.enemy_rook_behind_passer.eg(),
        w.knight_mobility.mg(),
        w.knight_mobility.eg(),
        w.bishop_mobility.mg(),
        w.bishop_mobility.eg(),
        w.rook_mobility.mg(),
        w.rook_mobility.eg(),
        w.queen_mobility.mg(),
        w.queen_mobility.eg(),
        w.bishop_pair.mg(),
        w.bishop_pair.eg(),
        w.rook_open_file.mg(),
        w.rook_open_file.eg(),
        w.rook_semi_open_file.mg(),
        w.rook_semi_open_file.eg(),
        w.rook_on_seventh.mg(),
        w.rook_on_seventh.eg(),
        w.knight_outpost.mg(),
        w.knight_outpost.eg(),
        w.king_shield_close,
        w.king_shield_far,
        w.king_open_file_penalty,
        w.tempo,
    );
    out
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

        // Joint analytical Adam tuner over all 818 PST + HCE parameters.
        let (_, empty_adam) = tune_joint_adam(&[], &perturbed, k, 5, 2.0, 1e-5, 2);
        assert_eq!(empty_adam, 0.0);
        let (adam_w, adam_mse) = tune_joint_adam(&loaded, &perturbed, k, 12, 5.0, 1e-5, 2);
        assert!(adam_mse <= mse_par_before + 1e-6);
        let formatted = format_rust_weights(&adam_w);
        assert!(formatted.contains("TUNED_PST"));
        let _ = std::fs::remove_file(&tmp);
    }
}
