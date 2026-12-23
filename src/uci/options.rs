//! Typed UCI engine options (`Hash`, `Threads`, `Move Overhead`).

use crate::ChessError;

/// Default, minimum, and maximum bounds for UCI options.
pub const DEFAULT_HASH_MB: usize = 16;
pub const MIN_HASH_MB: usize = 1;
pub const MAX_HASH_MB: usize = 4096;

pub const DEFAULT_THREADS: usize = 1;
pub const MIN_THREADS: usize = 1;
pub const MAX_THREADS: usize = 64;

pub const DEFAULT_MOVE_OVERHEAD_MS: u64 = 10;
pub const MAX_MOVE_OVERHEAD_MS: u64 = 5000;

/// Configured UCI options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UciOptions {
    pub hash_mb: usize,
    pub threads: usize,
    pub move_overhead_ms: u64,
}

impl Default for UciOptions {
    fn default() -> Self {
        Self {
            hash_mb: DEFAULT_HASH_MB,
            threads: DEFAULT_THREADS,
            move_overhead_ms: DEFAULT_MOVE_OVERHEAD_MS,
        }
    }
}

impl UciOptions {
    /// Emits standard UCI `option name ...` declaration lines.
    #[must_use]
    pub fn uci_declarations() -> Vec<String> {
        vec![
            format!(
                "option name Hash type spin default {DEFAULT_HASH_MB} min {MIN_HASH_MB} max {MAX_HASH_MB}"
            ),
            format!(
                "option name Threads type spin default {DEFAULT_THREADS} min {MIN_THREADS} max {MAX_THREADS}"
            ),
            format!(
                "option name Move Overhead type spin default {DEFAULT_MOVE_OVERHEAD_MS} min 0 max {MAX_MOVE_OVERHEAD_MS}"
            ),
            "option name Clear Hash type button".to_string(),
        ]
    }

    /// Applies a `setoption name <name> value <value>` update (case-insensitive on name).
    pub fn set(&mut self, name: &str, value: Option<&str>) -> Result<OptionUpdate, ChessError> {
        match name.to_ascii_lowercase().as_str() {
            "hash" => {
                let raw =
                    value.ok_or_else(|| ChessError::InvalidUci("missing Hash value".into()))?;
                let parsed: usize = raw
                    .parse()
                    .map_err(|_| ChessError::InvalidUci(format!("invalid Hash '{raw}'")))?;
                if !(MIN_HASH_MB..=MAX_HASH_MB).contains(&parsed) {
                    return Err(ChessError::InvalidUci(format!(
                        "Hash {parsed} out of range {MIN_HASH_MB}..={MAX_HASH_MB}"
                    )));
                }
                self.hash_mb = parsed;
                Ok(OptionUpdate::Hash(parsed))
            }
            "threads" => {
                let raw =
                    value.ok_or_else(|| ChessError::InvalidUci("missing Threads value".into()))?;
                let parsed: usize = raw
                    .parse()
                    .map_err(|_| ChessError::InvalidUci(format!("invalid Threads '{raw}'")))?;
                if !(MIN_THREADS..=MAX_THREADS).contains(&parsed) {
                    return Err(ChessError::InvalidUci(format!(
                        "Threads {parsed} out of range {MIN_THREADS}..={MAX_THREADS}"
                    )));
                }
                self.threads = parsed;
                Ok(OptionUpdate::Threads(parsed))
            }
            "move overhead" => {
                let raw = value
                    .ok_or_else(|| ChessError::InvalidUci("missing Move Overhead value".into()))?;
                let parsed: u64 = raw.parse().map_err(|_| {
                    ChessError::InvalidUci(format!("invalid Move Overhead '{raw}'"))
                })?;
                if parsed > MAX_MOVE_OVERHEAD_MS {
                    return Err(ChessError::InvalidUci(format!(
                        "Move Overhead {parsed} exceeds max {MAX_MOVE_OVERHEAD_MS}"
                    )));
                }
                self.move_overhead_ms = parsed;
                Ok(OptionUpdate::MoveOverhead(parsed))
            }
            "clear hash" => Ok(OptionUpdate::ClearHash),
            other => Err(ChessError::InvalidUci(format!("unknown option '{other}'"))),
        }
    }
}

/// Effect produced when a UCI option changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionUpdate {
    Hash(usize),
    Threads(usize),
    MoveOverhead(u64),
    ClearHash,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_and_applies_options() {
        let mut opts = UciOptions::default();
        assert_eq!(UciOptions::uci_declarations().len(), 4);
        assert_eq!(
            opts.set("Hash", Some("64")).unwrap(),
            OptionUpdate::Hash(64)
        );
        assert_eq!(opts.hash_mb, 64);
        assert_eq!(
            opts.set("threads", Some("4")).unwrap(),
            OptionUpdate::Threads(4)
        );
        assert_eq!(opts.threads, 4);
        assert_eq!(
            opts.set("Move Overhead", Some("25")).unwrap(),
            OptionUpdate::MoveOverhead(25)
        );
        assert_eq!(
            opts.set("Clear Hash", None).unwrap(),
            OptionUpdate::ClearHash
        );

        assert!(opts.set("Hash", Some("0")).is_err());
        assert!(opts.set("Hash", Some("abc")).is_err());
        assert!(opts.set("Hash", None).is_err());
        assert!(opts.set("Threads", Some("999")).is_err());
        assert!(opts.set("Threads", Some("abc")).is_err());
        assert!(opts.set("Threads", None).is_err());
        assert!(opts.set("Move Overhead", Some("99999")).is_err());
        assert!(opts.set("Move Overhead", Some("abc")).is_err());
        assert!(opts.set("Move Overhead", None).is_err());
        assert!(opts.set("Unknown", Some("1")).is_err());
    }
}
