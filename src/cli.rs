//! Command-line interface parsing for `chess-rs`.
//!
//! Parses CLI arguments via `clap` so both the binary and unit tests share exact argument handling.

use clap::{Parser, Subcommand};

use crate::engine::bench::DEFAULT_BENCH_DEPTH;

/// Top-level CLI options for the `chess-rs` UCI chess engine.
#[derive(Debug, Parser, PartialEq, Eq)]
#[command(
    name = "chess-rs",
    version,
    about = "A highly efficient, clean-room UCI chess engine in pure Rust"
)]
pub struct Cli {
    /// Optional subcommand; defaults to interactive UCI mode when omitted.
    #[command(subcommand)]
    pub command: Option<Command>,
}

/// Supported CLI subcommands.
#[derive(Debug, Subcommand, PartialEq, Eq)]
pub enum Command {
    /// Run the interactive UCI protocol loop (default mode).
    Uci,
    /// Print engine identification and build metadata.
    Info,
    /// Run Perft leaf-node count to `depth` from `startpos` or `--fen`.
    Perft {
        /// Search depth in plies.
        depth: u32,
        /// Optional FEN position (defaults to standard starting position).
        #[arg(long)]
        fen: Option<String>,
        /// Print per-root-move node breakdown.
        #[arg(long)]
        divide: bool,
    },
    /// Run the deterministic multi-position benchmark suite.
    Bench {
        /// Search depth per position.
        #[arg(default_value_t = DEFAULT_BENCH_DEPTH)]
        depth: u8,
    },
    /// Generate quiet self-play `(FEN | cp | wdl)` samples for Texel & NNUE training.
    Datagen {
        /// Output dataset file path.
        #[arg(long)]
        output: String,
        /// Number of self-play games to play.
        #[arg(long, default_value_t = 1000)]
        games: usize,
        /// Number of worker threads.
        #[arg(long, default_value_t = 4)]
        threads: usize,
        /// Fixed node budget per move.
        #[arg(long, default_value_t = 5000)]
        nodes: u64,
        /// Random opening plies per game.
        #[arg(long, default_value_t = 8)]
        random_plies: usize,
        /// PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Run multi-threaded Texel coordinate-descent tuning on a `datagen` dataset.
    Tune {
        /// Input dataset path (`FEN | cp | wdl`).
        #[arg(long)]
        dataset: String,
        /// Epochs per step size (`[8, 4, 2, 1]`).
        #[arg(long, default_value_t = 4)]
        epochs: usize,
        /// Worker threads.
        #[arg(long, default_value_t = 4)]
        threads: usize,
        /// Blend weight for search score vs. game WDL in `[0, 100]` percent.
        #[arg(long, default_value_t = 50)]
        blend_pct: u8,
    },
}

/// Parses CLI arguments from an iterator of strings.
pub fn parse_from<I, T>(itr: I) -> Result<Cli, clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    Cli::try_parse_from(itr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_mode_has_no_subcommand() {
        let cli = parse_from(["chess-rs"]).expect("default args should parse");
        assert_eq!(cli.command, None);
    }

    #[test]
    fn parses_all_subcommands() {
        let uci = parse_from(["chess-rs", "uci"]).expect("uci subcommand should parse");
        assert_eq!(uci.command, Some(Command::Uci));

        let info = parse_from(["chess-rs", "info"]).expect("info subcommand should parse");
        assert_eq!(info.command, Some(Command::Info));

        let perft = parse_from(["chess-rs", "perft", "4", "--divide"])
            .expect("perft subcommand should parse");
        assert_eq!(
            perft.command,
            Some(Command::Perft {
                depth: 4,
                fen: None,
                divide: true
            })
        );

        let bench = parse_from(["chess-rs", "bench", "6"]).expect("bench should parse");
        assert_eq!(bench.command, Some(Command::Bench { depth: 6 }));

        let dg = parse_from([
            "chess-rs",
            "datagen",
            "--output",
            "data.txt",
            "--games",
            "50",
            "--threads",
            "2",
        ])
        .expect("datagen should parse");
        assert_eq!(
            dg.command,
            Some(Command::Datagen {
                output: "data.txt".to_string(),
                games: 50,
                threads: 2,
                nodes: 5000,
                random_plies: 8,
                seed: 42,
            })
        );

        let tn = parse_from(["chess-rs", "tune", "--dataset", "data.txt", "--epochs", "3"])
            .expect("tune should parse");
        assert_eq!(
            tn.command,
            Some(Command::Tune {
                dataset: "data.txt".to_string(),
                epochs: 3,
                threads: 4,
                blend_pct: 50,
            })
        );
    }

    #[test]
    fn rejects_unknown_option() {
        let err = parse_from(["chess-rs", "--no-such-option"]).unwrap_err();
        assert_eq!(err.exit_code(), 2);
    }
}
