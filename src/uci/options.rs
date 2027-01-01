//! Typed UCI engine options (`Hash`, `Threads`, `Move Overhead`, `Ponder`, `UCI_ShowWDL`,
//! `OwnBook`, `BookFile`, `UseNNUE`, `EvalFile`, `EvalFileSmall`, `DualNetThreshold`,
//! `SyzygyPath`, `SyzygyProbeDepth`, `UCI_Chess960`, `Clear Hash`).

use crate::ChessError;
use crate::eval::nnue::DEFAULT_DUAL_NET_THRESHOLD;

/// Default, minimum, and maximum bounds for UCI options.
pub const DEFAULT_HASH_MB: usize = 16;
pub const MIN_HASH_MB: usize = 1;
pub const MAX_HASH_MB: usize = 65_536;

pub const DEFAULT_THREADS: usize = 1;
pub const MIN_THREADS: usize = 1;
pub const MAX_THREADS: usize = 64;

pub const DEFAULT_MOVE_OVERHEAD_MS: u64 = 10;
pub const MAX_MOVE_OVERHEAD_MS: u64 = 5000;

pub const MAX_DUAL_NET_THRESHOLD: i32 = 2000;

pub const DEFAULT_SYZYGY_PROBE_DEPTH: u8 = 1;
pub const MAX_SYZYGY_PROBE_DEPTH: u8 = 100;

/// Configured UCI options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UciOptions {
    pub hash_mb: usize,
    pub threads: usize,
    pub move_overhead_ms: u64,
    pub ponder: bool,
    pub show_wdl: bool,
    pub own_book: bool,
    pub book_file: String,
    pub use_nnue: bool,
    pub eval_file: String,
    pub eval_file_small: String,
    pub dual_net_threshold: i32,
    pub syzygy_path: String,
    pub syzygy_probe_depth: u8,
}

impl Default for UciOptions {
    fn default() -> Self {
        Self {
            hash_mb: DEFAULT_HASH_MB,
            threads: DEFAULT_THREADS,
            move_overhead_ms: DEFAULT_MOVE_OVERHEAD_MS,
            ponder: false,
            show_wdl: false,
            own_book: true,
            book_file: String::new(),
            use_nnue: true,
            eval_file: String::new(),
            eval_file_small: String::new(),
            dual_net_threshold: DEFAULT_DUAL_NET_THRESHOLD,
            syzygy_path: String::new(),
            syzygy_probe_depth: DEFAULT_SYZYGY_PROBE_DEPTH,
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
            "option name Ponder type check default false".to_string(),
            "option name UCI_ShowWDL type check default false".to_string(),
            "option name OwnBook type check default true".to_string(),
            "option name BookFile type string default <empty>".to_string(),
            "option name UseNNUE type check default true".to_string(),
            "option name EvalFile type string default <empty>".to_string(),
            "option name EvalFileSmall type string default <empty>".to_string(),
            format!(
                "option name DualNetThreshold type spin default {DEFAULT_DUAL_NET_THRESHOLD} min 0 max {MAX_DUAL_NET_THRESHOLD}"
            ),
            "option name SyzygyPath type string default <empty>".to_string(),
            format!(
                "option name SyzygyProbeDepth type spin default {DEFAULT_SYZYGY_PROBE_DEPTH} min 1 max {MAX_SYZYGY_PROBE_DEPTH}"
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
            "ponder" => {
                let parsed = parse_uci_bool("Ponder", value)?;
                self.ponder = parsed;
                Ok(OptionUpdate::Ponder(parsed))
            }
            "uci_showwdl" => {
                let parsed = parse_uci_bool("UCI_ShowWDL", value)?;
                self.show_wdl = parsed;
                Ok(OptionUpdate::UciShowWdl(parsed))
            }
            "ownbook" => {
                let parsed = parse_uci_bool("OwnBook", value)?;
                self.own_book = parsed;
                Ok(OptionUpdate::OwnBook(parsed))
            }
            "bookfile" => {
                let path = value.unwrap_or("").to_string();
                self.book_file = path.clone();
                Ok(OptionUpdate::BookFile(path))
            }
            "usennue" => {
                let parsed = parse_uci_bool("UseNNUE", value)?;
                self.use_nnue = parsed;
                Ok(OptionUpdate::UseNnue(parsed))
            }
            "evalfile" => {
                let path = value.unwrap_or("").to_string();
                self.eval_file = path.clone();
                Ok(OptionUpdate::EvalFile(path))
            }
            "evalfilesmall" => {
                let path = value.unwrap_or("").to_string();
                self.eval_file_small = path.clone();
                Ok(OptionUpdate::EvalFileSmall(path))
            }
            "dualnetthreshold" => {
                let raw = value.ok_or_else(|| {
                    ChessError::InvalidUci("missing DualNetThreshold value".into())
                })?;
                let parsed: i32 = raw.parse().map_err(|_| {
                    ChessError::InvalidUci(format!("invalid DualNetThreshold '{raw}'"))
                })?;
                if !(0..=MAX_DUAL_NET_THRESHOLD).contains(&parsed) {
                    return Err(ChessError::InvalidUci(format!(
                        "DualNetThreshold {parsed} out of range 0..={MAX_DUAL_NET_THRESHOLD}"
                    )));
                }
                self.dual_net_threshold = parsed;
                Ok(OptionUpdate::DualNetThreshold(parsed))
            }
            "syzygypath" => {
                let path = value.unwrap_or("").to_string();
                self.syzygy_path = path.clone();
                Ok(OptionUpdate::SyzygyPath(path))
            }
            "syzygyprobedepth" => {
                let raw = value.ok_or_else(|| {
                    ChessError::InvalidUci("missing SyzygyProbeDepth value".into())
                })?;
                let parsed: u8 = raw.parse().map_err(|_| {
                    ChessError::InvalidUci(format!("invalid SyzygyProbeDepth '{raw}'"))
                })?;
                if !(1..=MAX_SYZYGY_PROBE_DEPTH).contains(&parsed) {
                    return Err(ChessError::InvalidUci(format!(
                        "SyzygyProbeDepth {parsed} out of range 1..={MAX_SYZYGY_PROBE_DEPTH}"
                    )));
                }
                self.syzygy_probe_depth = parsed;
                Ok(OptionUpdate::SyzygyProbeDepth(parsed))
            }
            "uci_chess960" => {
                let parsed = parse_uci_bool("UCI_Chess960", value)?;
                Ok(OptionUpdate::UciChess960(parsed))
            }
            "clear hash" => Ok(OptionUpdate::ClearHash),
            other => Err(ChessError::InvalidUci(format!("unknown option '{other}'"))),
        }
    }
}

fn parse_uci_bool(name: &str, value: Option<&str>) -> Result<bool, ChessError> {
    let raw = value.ok_or_else(|| ChessError::InvalidUci(format!("missing {name} value")))?;
    match raw.to_ascii_lowercase().as_str() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(ChessError::InvalidUci(format!(
            "invalid {name} '{raw}' (expected true/false)"
        ))),
    }
}

/// Effect produced when a UCI option changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OptionUpdate {
    Hash(usize),
    Threads(usize),
    MoveOverhead(u64),
    Ponder(bool),
    UciShowWdl(bool),
    OwnBook(bool),
    BookFile(String),
    UseNnue(bool),
    EvalFile(String),
    EvalFileSmall(String),
    DualNetThreshold(i32),
    SyzygyPath(String),
    SyzygyProbeDepth(u8),
    UciChess960(bool),
    ClearHash,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_and_applies_options() {
        let mut opts = UciOptions::default();
        assert_eq!(UciOptions::uci_declarations().len(), 14);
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
            opts.set("Ponder", Some("true")).unwrap(),
            OptionUpdate::Ponder(true)
        );
        assert!(opts.ponder);
        assert_eq!(
            opts.set("UCI_ShowWDL", Some("true")).unwrap(),
            OptionUpdate::UciShowWdl(true)
        );
        assert!(opts.show_wdl);
        assert_eq!(
            opts.set("OwnBook", Some("false")).unwrap(),
            OptionUpdate::OwnBook(false)
        );
        assert_eq!(
            opts.set("BookFile", Some("gm2001.bin")).unwrap(),
            OptionUpdate::BookFile("gm2001.bin".into())
        );
        assert_eq!(
            opts.set("UseNNUE", Some("true")).unwrap(),
            OptionUpdate::UseNnue(true)
        );
        assert_eq!(
            opts.set("UseNNUE", Some("false")).unwrap(),
            OptionUpdate::UseNnue(false)
        );
        assert_eq!(
            opts.set("EvalFile", Some("net.cnue")).unwrap(),
            OptionUpdate::EvalFile("net.cnue".into())
        );
        assert_eq!(
            opts.set("EvalFileSmall", Some("small.cnue")).unwrap(),
            OptionUpdate::EvalFileSmall("small.cnue".into())
        );
        assert_eq!(
            opts.set("DualNetThreshold", Some("300")).unwrap(),
            OptionUpdate::DualNetThreshold(300)
        );
        assert_eq!(opts.dual_net_threshold, 300);
        assert_eq!(
            opts.set("SyzygyPath", Some("/tmp")).unwrap(),
            OptionUpdate::SyzygyPath("/tmp".into())
        );
        assert_eq!(
            opts.set("SyzygyProbeDepth", Some("4")).unwrap(),
            OptionUpdate::SyzygyProbeDepth(4)
        );
        assert_eq!(opts.syzygy_probe_depth, 4);
        assert_eq!(
            opts.set("UCI_Chess960", Some("false")).unwrap(),
            OptionUpdate::UciChess960(false)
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
        assert!(opts.set("Ponder", Some("maybe")).is_err());
        assert!(opts.set("UCI_ShowWDL", Some("1")).is_err());
        assert!(opts.set("SyzygyProbeDepth", Some("0")).is_err());
        assert!(opts.set("SyzygyProbeDepth", Some("abc")).is_err());
        assert!(opts.set("DualNetThreshold", Some("-1")).is_err());
        assert!(opts.set("DualNetThreshold", Some("9999")).is_err());
        assert!(opts.set("DualNetThreshold", Some("abc")).is_err());
        assert!(opts.set("DualNetThreshold", None).is_err());
        assert!(opts.set("SyzygyProbeDepth", None).is_err());
        assert!(opts.set("UseNNUE", Some("maybe")).is_err());
        assert!(opts.set("UseNNUE", None).is_err());
        assert!(opts.set("OwnBook", Some("yes")).is_err());
        assert!(opts.set("Unknown", Some("1")).is_err());
    }
}
