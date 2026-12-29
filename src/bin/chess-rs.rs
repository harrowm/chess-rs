//! Thin CLI binary wrapper for `chess-rs`.

#![forbid(unsafe_code)]

use std::io::{self, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use chess_rs::board::Position;
use chess_rs::cli::{Cli, Command};
use chess_rs::engine::bench::run_bench;
use chess_rs::engine::datagen::{DatagenConfig, generate_dataset_to_file_with_progress};
use chess_rs::eval::hce::HceWeights;
use chess_rs::eval::nnue::NnueEvaluator;
use chess_rs::eval::nnue_train::{NnueTrainConfig, load_nnue_datasets, train_nnue};
use chess_rs::eval::texel::{
    format_rust_weights, load_dataset_file, mean_squared_error_par, optimize_k, tune_joint_adam,
    tune_weights_par,
};
use chess_rs::uci::UciSession;
use clap::Parser;

fn main() {
    let cli = Cli::parse();
    match cli.command {
        None | Some(Command::Uci) => {
            let stdin = io::stdin();
            let stdout = io::stdout();
            let session = UciSession::new();
            if let Err(e) = session.run_async(BufReader::new(stdin.lock()), stdout) {
                eprintln!("io error: {e}");
                std::process::exit(1);
            }
        }
        Some(Command::Info) => {
            println!("{} by {}", chess_rs::id_name(), chess_rs::ENGINE_AUTHOR);
        }
        Some(Command::Perft { depth, fen, divide }) => {
            let mut pos = match fen {
                Some(f) => Position::from_fen(&f).unwrap_or_else(|e| {
                    eprintln!("error: {e}");
                    std::process::exit(2);
                }),
                None => Position::startpos(),
            };
            let start = Instant::now();
            let nodes = if divide {
                let rows = pos.perft_divide(depth);
                let mut total = 0u64;
                for (mv, count) in rows {
                    println!("{mv}: {count}");
                    total += count;
                }
                total
            } else {
                pos.perft(depth)
            };
            let elapsed = start.elapsed().as_secs_f64().max(1e-9);
            let nps = (nodes as f64 / elapsed) as u64;
            println!("Nodes: {nodes} ({elapsed:.3}s, {nps} nps)");
        }
        Some(Command::Bench { depth }) => {
            let res = run_bench(&NnueEvaluator::default(), depth);
            println!(
                "Bench depth {} ({} positions): {} nodes in {:.3}s ({} nps)",
                res.depth,
                res.positions,
                res.total_nodes,
                res.elapsed.as_secs_f64(),
                res.nps()
            );
        }
        Some(Command::Datagen {
            output,
            games,
            threads,
            nodes,
            random_plies,
            max_per_game,
            seed,
            progress_secs,
            book,
            opening_max_cp,
            max_score_cp,
            max_capture_see,
        }) => {
            let start = Instant::now();
            let cfg = DatagenConfig {
                games,
                threads,
                nodes_per_move: nodes,
                random_plies,
                max_samples_per_game: max_per_game,
                seed,
                opening_book: book.map(PathBuf::from),
                opening_max_cp,
                max_score_cp,
                max_capture_see,
            };
            let interval = (progress_secs > 0).then(|| Duration::from_secs(progress_secs));
            let stats =
                generate_dataset_to_file_with_progress(&cfg, Path::new(&output), interval, |p| {
                    let secs = p.elapsed.as_secs_f64().max(1e-9);
                    let pct = if p.total_games > 0 {
                        (p.games_completed as f64 / p.total_games as f64) * 100.0
                    } else {
                        100.0
                    };
                    let gps = p.games_completed as f64 / secs;
                    let sps = p.samples_written as f64 / secs;
                    let eta = if gps > 0.0 && p.total_games > p.games_completed {
                        (p.total_games - p.games_completed) as f64 / gps
                    } else {
                        0.0
                    };
                    let stall = if p.delta_games == 0 {
                        " [STALL WARNING]"
                    } else {
                        ""
                    };
                    println!(
                        "[datagen] {:5.0}s | games={}/{} ({:5.1}%, +{}) | samples={} | {:.1} g/s ({:.0} s/s) | eta={:.0}s{}",
                        secs,
                        p.games_completed,
                        p.total_games,
                        pct,
                        p.delta_games,
                        p.samples_written,
                        gps,
                        sps,
                        eta,
                        stall
                    );
                    let _ = io::stdout().flush();
                })
                .unwrap_or_else(|e| {
                    eprintln!("datagen error: {e}");
                    std::process::exit(2);
                });
            let secs = start.elapsed().as_secs_f64().max(1e-9);
            println!(
                "Datagen complete: {} games, {} quiet samples ({} openings rejected, {} tactical skips) in {:.2}s ({:.0} samples/s) -> {}",
                stats.games_completed,
                stats.samples_written,
                stats.openings_rejected,
                stats.samples_filtered_tactical,
                secs,
                stats.samples_written as f64 / secs,
                output
            );
        }
        Some(Command::Tune {
            dataset,
            epochs,
            threads,
            blend_pct,
            joint,
            lr_x100,
            l2_e7,
            output_rust,
        }) => {
            let start = Instant::now();
            let blend = f64::from(blend_pct.min(100)) / 100.0;
            let raw = load_dataset_file(Path::new(&dataset), 0.0, 1.0).unwrap_or_else(|e| {
                eprintln!("tune load error: {e}");
                std::process::exit(2);
            });
            let init = HceWeights::default();
            let k = optimize_k(&raw[..raw.len().min(50_000)], &init);
            let full = load_dataset_file(Path::new(&dataset), blend, k).unwrap_or_else(|e| {
                eprintln!("tune load error: {e}");
                std::process::exit(2);
            });
            let split = (full.len() * 85) / 100;
            let (train, val) = full.split_at(split);
            let train_before = mean_squared_error_par(train, &init, k, threads);
            let val_before = mean_squared_error_par(val, &init, k, threads);
            let (tuned, train_after) = if joint {
                let lr = f64::from(lr_x100) / 100.0;
                let l2 = f64::from(l2_e7) * 1e-7;
                tune_joint_adam(train, &init, k, epochs, lr, l2, threads)
            } else {
                tune_weights_par(train, &init, k, epochs, &[8, 4, 2, 1], threads)
            };
            let val_after = mean_squared_error_par(val, &tuned, k, threads);
            println!(
                "Texel tune ({}, {} train / {} val, K={:.4}, blend={:.2}) in {:.2}s:",
                if joint { "joint-818-adam" } else { "coord" },
                train.len(),
                val.len(),
                k,
                blend,
                start.elapsed().as_secs_f64()
            );
            println!("  Train MSE: {:.6} -> {:.6}", train_before, train_after);
            println!("  Val   MSE: {:.6} -> {:.6}", val_before, val_after);
            let rust_src = format_rust_weights(&tuned);
            if let Some(out_path) = output_rust {
                std::fs::write(&out_path, &rust_src).unwrap_or_else(|e| {
                    eprintln!("write error: {e}");
                    std::process::exit(2);
                });
                println!("Wrote tuned Rust weights -> {out_path}");
            } else {
                println!("{rust_src}");
            }
        }
        Some(Command::TrainNnue {
            dataset,
            output,
            epochs,
            batch_size,
            threads,
            blend_pct,
            lr_e4,
            seed,
            progress_secs,
        }) => {
            let start = Instant::now();
            let blend = f32::from(blend_pct.min(100)) / 100.0;
            let paths: Vec<&Path> = dataset.iter().map(Path::new).collect();
            let samples = load_nnue_datasets(&paths, blend, threads).unwrap_or_else(|e| {
                eprintln!("train-nnue load error: {e}");
                std::process::exit(2);
            });
            println!(
                "Loaded {} NNUE training samples in {:.2}s (blend={:.2})",
                samples.len(),
                start.elapsed().as_secs_f64(),
                blend
            );
            let _ = io::stdout().flush();
            let lr_start = lr_e4 as f32 * 1e-4;
            let cfg = NnueTrainConfig {
                epochs,
                batch_size,
                threads,
                lr_start,
                lr_end: lr_start * 0.1,
                search_blend: blend,
                seed,
                progress_interval: (progress_secs > 0).then(|| Duration::from_secs(progress_secs)),
            };
            let t0 = Instant::now();
            let res = train_nnue(&samples, &cfg, |ep, tmse, vmse, lr| {
                println!(
                    "  epoch {:2}/{:2} | train_mse={:.6} val_mse={:.6} lr={:.5} ({:.1}s)",
                    ep,
                    epochs,
                    tmse,
                    vmse,
                    lr,
                    t0.elapsed().as_secs_f64()
                );
                let _ = io::stdout().flush();
            });
            let bytes = res.network.to_bytes();
            std::fs::write(&output, &bytes).unwrap_or_else(|e| {
                eprintln!("train-nnue write error: {e}");
                std::process::exit(2);
            });
            println!(
                "Saved CNUE ({} bytes) -> {} | best_val_mse={:.6} quantized_val_mse={:.6}",
                bytes.len(),
                output,
                res.best_val_mse,
                res.quantized_val_mse
            );
        }
    }
}
