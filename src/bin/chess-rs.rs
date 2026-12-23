//! Thin CLI binary wrapper for `chess-rs`.

#![forbid(unsafe_code)]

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
    }
}
