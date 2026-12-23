//! Thin CLI binary wrapper for `chess-rs`.

#![forbid(unsafe_code)]

use std::io::{self, BufReader};
use std::time::Instant;

use chess_rs::board::Position;
use chess_rs::cli::{Cli, Command};
use chess_rs::engine::bench::run_bench;
use chess_rs::eval::hce::HceEvaluator;
use chess_rs::uci::UciSession;
use clap::Parser;

fn main() {
    let cli = Cli::parse();
    match cli.command {
        None | Some(Command::Uci) => {
            let stdin = io::stdin();
            let stdout = io::stdout();
            let mut session = UciSession::new();
            let mut out = stdout.lock();
            if let Err(e) = session.run(BufReader::new(stdin.lock()), &mut out) {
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
            let res = run_bench(&HceEvaluator::default(), depth);
            println!(
                "Bench depth {} ({} positions): {} nodes in {:.3}s ({} nps)",
                res.depth,
                res.positions,
                res.total_nodes,
                res.elapsed.as_secs_f64(),
                res.nps()
            );
        }
    }
}
