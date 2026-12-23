//! Thin CLI binary wrapper for `chess-rs`.

#![forbid(unsafe_code)]

use std::time::Instant;

use chess_rs::board::Position;
use chess_rs::cli::{Cli, Command};
use clap::Parser;

fn main() {
    let cli = Cli::parse();
    match cli.command {
        None | Some(Command::Uci) => {
            println!("id name {}", chess_rs::id_name());
            println!("id author {}", chess_rs::ENGINE_AUTHOR);
            println!("uciok");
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
    }
}
