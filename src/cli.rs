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
        /// Maximum quiet samples kept per game (`0` = keep all).
        #[arg(long, default_value_t = 12)]
        max_per_game: usize,
        /// PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Progress heartbeat interval in seconds (`0` disables periodic reporting).
        #[arg(long, default_value_t = 300)]
        progress_secs: u64,
        /// Optional `.epd`/`.fen` opening book path (defaults to `startpos`).
        #[arg(long)]
        book: Option<String>,
        /// Reject randomized openings exceeding `|cp| > opening_max_cp` (`0` = disabled).
        #[arg(long, default_value_t = 350)]
        opening_max_cp: i32,
        /// Discard samples with `|score_cp| >= max_score_cp`.
        #[arg(long, default_value_t = 1200)]
        max_score_cp: i32,
        /// Discard positions with any legal capture/promotion having `SEE >= max_capture_see` (`0` = disabled).
        #[arg(long, default_value_t = 100)]
        max_capture_see: i32,
    },
    /// Run multi-threaded Texel tuning (coordinate descent or joint 818-param PST+HCE Adam).
    Tune {
        /// Input dataset path (`FEN | cp | wdl`).
        #[arg(long)]
        dataset: String,
        /// Tuning epochs (per step for coordinate descent, or total Adam epochs for `--joint`).
        #[arg(long, default_value_t = 4)]
        epochs: usize,
        /// Worker threads.
        #[arg(long, default_value_t = 4)]
        threads: usize,
        /// Blend weight for search score vs. game WDL in `[0, 100]` percent.
        #[arg(long, default_value_t = 50)]
        blend_pct: u8,
        /// Tune all 818 PST + HCE weights jointly via L2-regularized analytical Adam.
        #[arg(long)]
        joint: bool,
        /// Adam learning rate in hundredths (`100` = `1.00`, used with `--joint`).
        #[arg(long, default_value_t = 100)]
        lr_x100: u32,
        /// L2 regularization strength in `1e-7` units (`100` = `1e-5`, used with `--joint`).
        #[arg(long, default_value_t = 100)]
        l2_e7: u32,
        /// Optional path to write formatted Rust `TUNED_PST` + HCE weights.
        #[arg(long)]
        output_rust: Option<String>,
    },
    /// Train a quantized `(768 -> 256)x2 -> 1` SCReLU NNUE network from `datagen` datasets.
    TrainNnue {
        /// One or more input dataset files (`FEN | cp | wdl`).
        #[arg(long, required = true)]
        dataset: Vec<String>,
        /// Output `.cnue` binary network path.
        #[arg(long)]
        output: String,
        /// Number of training epochs.
        #[arg(long, default_value_t = 25)]
        epochs: usize,
        /// Mini-batch size.
        #[arg(long, default_value_t = 16384)]
        batch_size: usize,
        /// Worker threads.
        #[arg(long, default_value_t = 8)]
        threads: usize,
        /// Blend weight for search score vs. game WDL in `[0, 100]` percent.
        #[arg(long, default_value_t = 50)]
        blend_pct: u8,
        /// Starting learning rate in `1e-4` units (`15` = `0.0015`).
        #[arg(long, default_value_t = 15)]
        lr_e4: u32,
        /// Deterministic training seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Intra-epoch progress heartbeat interval in seconds (`0` disables mid-epoch reporting).
        #[arg(long, default_value_t = 300)]
        progress_secs: u64,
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
                max_per_game: 12,
                seed: 42,
                progress_secs: 300,
                book: None,
                opening_max_cp: 350,
                max_score_cp: 1200,
                max_capture_see: 100,
            })
        );

        let tn = parse_from([
            "chess-rs",
            "tune",
            "--dataset",
            "data.txt",
            "--epochs",
            "3",
            "--joint",
        ])
        .expect("tune should parse");
        assert_eq!(
            tn.command,
            Some(Command::Tune {
                dataset: "data.txt".to_string(),
                epochs: 3,
                threads: 4,
                blend_pct: 50,
                joint: true,
                lr_x100: 100,
                l2_e7: 100,
                output_rust: None,
            })
        );

        let nn = parse_from([
            "chess-rs",
            "train-nnue",
            "--dataset",
            "a.txt",
            "--dataset",
            "b.txt",
            "--output",
            "net.cnue",
            "--epochs",
            "10",
        ])
        .expect("train-nnue should parse");
        assert_eq!(
            nn.command,
            Some(Command::TrainNnue {
                dataset: vec!["a.txt".to_string(), "b.txt".to_string()],
                output: "net.cnue".to_string(),
                epochs: 10,
                batch_size: 16384,
                threads: 8,
                blend_pct: 50,
                lr_e4: 15,
                seed: 42,
                progress_secs: 300,
            })
        );
    }

    #[test]
    fn rejects_unknown_option() {
        let err = parse_from(["chess-rs", "--no-such-option"]).unwrap_err();
        assert_eq!(err.exit_code(), 2);
    }
}
