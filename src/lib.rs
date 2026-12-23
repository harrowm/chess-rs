//! `chess-rs`: a highly efficient, clean-room UCI chess engine in pure Rust.
//!
//! Architecture layers (lower layers never import upper layers):
//! `bin -> uci -> engine -> search -> eval -> board`.

#![forbid(unsafe_code)]

use thiserror::Error;

pub mod board;
pub mod cli;
pub mod engine;
pub mod eval;
pub mod search;
pub mod uci;

/// Engine display name used in UCI `id name` and CLI banners.
pub const ENGINE_NAME: &str = "chess-rs";

/// Engine author string used in UCI `id author`.
pub const ENGINE_AUTHOR: &str = "Malcolm Harrow";

/// Crate version string from `Cargo.toml`.
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Top-level error type for `chess-rs`.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ChessError {
    /// Invalid FEN string encountered while parsing a board position.
    #[error("invalid FEN: {0}")]
    InvalidFen(String),
    /// Invalid UCI command or option value.
    #[error("invalid UCI command: {0}")]
    InvalidUci(String),
    /// Invalid or illegal chess move notation.
    #[error("invalid move: {0}")]
    InvalidMove(String),
}

/// Formats the full UCI `id name` string.
#[must_use]
pub fn id_name() -> String {
    format!("{ENGINE_NAME} {ENGINE_VERSION}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_name_includes_engine_and_version() {
        let name = id_name();
        assert!(name.starts_with("chess-rs "));
        assert!(name.ends_with(ENGINE_VERSION));
        assert_eq!(ENGINE_AUTHOR, "Malcolm Harrow");
    }

    #[test]
    fn error_variants_format_cleanly() {
        assert_eq!(
            ChessError::InvalidFen("bad".into()).to_string(),
            "invalid FEN: bad"
        );
        assert_eq!(
            ChessError::InvalidUci("oops".into()).to_string(),
            "invalid UCI command: oops"
        );
        assert_eq!(
            ChessError::InvalidMove("e2e9".into()).to_string(),
            "invalid move: e2e9"
        );
    }
}
