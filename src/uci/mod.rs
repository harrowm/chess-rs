//! Pure UCI protocol session and I/O loop.
//!
//! `UciSession` operates on generic `io::BufRead` / `io::Write` streams so the entire protocol
//! can be tested deterministically in memory without spawning subprocesses.

pub mod options;
pub mod parser;

use std::io::{self, BufRead, Write};

use crate::board::moves::MoveList;
use crate::engine::Engine;
use crate::engine::bench::{DEFAULT_BENCH_DEPTH, run_bench};
use crate::engine::time::TimeManager;
use crate::eval::hce::HceEvaluator;
use crate::search::{SearchLimits, format_uci_score};
use crate::uci::options::{OptionUpdate, UciOptions};
use crate::uci::parser::{GoParams, UciCommand, parse_command};

/// Stateful UCI handler wrapping an `Engine` and `UciOptions`.
#[derive(Debug, Default)]
pub struct UciSession {
    engine: Engine,
    options: UciOptions,
}

impl UciSession {
    /// Creates a fresh UCI session.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Processes a single UCI command line, writing responses to `out`.
    /// Returns `Ok(false)` when `quit` is received, `Ok(true)` otherwise.
    pub fn handle_line<W: Write>(&mut self, line: &str, out: &mut W) -> io::Result<bool> {
        let cmd = match parse_command(line) {
            Ok(c) => c,
            Err(e) => {
                writeln!(out, "info string {e}")?;
                out.flush()?;
                return Ok(true);
            }
        };

        match cmd {
            UciCommand::Empty | UciCommand::Stop => {}
            UciCommand::Quit => return Ok(false),
            UciCommand::Uci => {
                writeln!(out, "id name {}", crate::id_name())?;
                writeln!(out, "id author {}", crate::ENGINE_AUTHOR)?;
                for opt in UciOptions::uci_declarations() {
                    writeln!(out, "{opt}")?;
                }
                writeln!(out, "uciok")?;
            }
            UciCommand::IsReady => {
                writeln!(out, "readyok")?;
            }
            UciCommand::UciNewGame => {
                self.engine.new_game();
            }
            UciCommand::SetOption { name, value } => {
                match self.options.set(&name, value.as_deref()) {
                    Ok(OptionUpdate::Hash(mb)) => self.engine.set_hash_mb(mb),
                    Ok(OptionUpdate::Threads(t)) => self.engine.threads = t,
                    Ok(OptionUpdate::MoveOverhead(ms)) => self.engine.move_overhead_ms = ms,
                    Ok(OptionUpdate::OwnBook(flag)) => self.engine.own_book = flag,
                    Ok(OptionUpdate::BookFile(path)) if path.is_empty() || path == "<empty>" => {
                        self.engine.clear_book();
                    }
                    Ok(OptionUpdate::BookFile(path)) => {
                        match self.engine.load_book(std::path::Path::new(&path)) {
                            Ok(n) => {
                                writeln!(out, "info string loaded book '{path}' ({n} entries)")?
                            }
                            Err(e) => writeln!(out, "info string {e}")?,
                        }
                    }
                    Ok(OptionUpdate::UseNnue(flag)) => self.engine.use_nnue = flag,
                    Ok(OptionUpdate::EvalFile(path)) if !path.is_empty() && path != "<empty>" => {
                        match crate::eval::nnue::NnueEvaluator::from_file(std::path::Path::new(
                            &path,
                        )) {
                            Ok(nnue) => self.engine.nnue = nnue,
                            Err(e) => writeln!(out, "info string {e}")?,
                        }
                    }
                    Ok(
                        OptionUpdate::EvalFile(_)
                        | OptionUpdate::SyzygyPath(_)
                        | OptionUpdate::UciChess960(false),
                    ) => {}
                    Ok(OptionUpdate::UciChess960(true)) => {
                        writeln!(
                            out,
                            "info string Chess960 is not enabled; playing standard chess"
                        )?;
                    }
                    Ok(OptionUpdate::ClearHash) => self.engine.clear_hash(),
                    Err(e) => writeln!(out, "info string {e}")?,
                }
            }
            UciCommand::Position { position, moves } => {
                if let Err(e) = self.engine.set_position(position, &moves) {
                    writeln!(out, "info string {e}")?;
                }
            }
            UciCommand::Display => {
                writeln!(out, "{}", self.engine.position())?;
            }
            UciCommand::Bench(depth) => {
                let d = depth.unwrap_or(DEFAULT_BENCH_DEPTH);
                let res = run_bench(&HceEvaluator::default(), d);
                writeln!(
                    out,
                    "info string bench depth {} positions {} nodes {} nps {}",
                    res.depth,
                    res.positions,
                    res.total_nodes,
                    res.nps()
                )?;
            }
            UciCommand::Go(params) => {
                self.handle_go(params, out)?;
            }
        }
        out.flush()?;
        Ok(true)
    }

    fn handle_go<W: Write>(&mut self, params: GoParams, out: &mut W) -> io::Result<()> {
        if let Some(depth) = params.perft {
            let rows = self.engine.position_mut().perft_divide(depth);
            let mut total = 0u64;
            for (mv, count) in rows {
                writeln!(out, "{mv}: {count}")?;
                total += count;
            }
            writeln!(out, "\nNodes searched: {total}")?;
            return Ok(());
        }

        let limits = self.limits_from_go(&params);
        let mut io_err: Option<io::Error> = None;
        let result = self.engine.search(limits, |info| {
            if io_err.is_some() {
                return;
            }
            let nps = info
                .nodes
                .saturating_mul(1000)
                .checked_div(info.elapsed_ms)
                .unwrap_or(info.nodes);
            let pv_str: String = info
                .pv
                .iter()
                .map(|m| m.to_uci())
                .collect::<Vec<_>>()
                .join(" ");
            if let Err(e) = writeln!(
                out,
                "info depth {} score {} nodes {} nps {} hashfull {} time {} pv {}",
                info.depth,
                format_uci_score(info.score),
                info.nodes,
                nps,
                info.hashfull,
                info.elapsed_ms,
                pv_str
            ) {
                io_err = Some(e);
            }
        });
        if let Some(e) = io_err {
            return Err(e);
        }
        writeln!(out, "bestmove {}", result.best_move.to_uci())?;
        Ok(())
    }

    fn limits_from_go(&self, params: &GoParams) -> SearchLimits {
        let mut legal = MoveList::new();
        self.engine.position().generate_legal(&mut legal);
        let budget = TimeManager::allocate(
            params,
            self.engine.position().side_to_move(),
            self.engine.move_overhead_ms,
            legal.len() == 1,
        );

        SearchLimits {
            max_depth: params.depth,
            max_nodes: params.nodes,
            soft_time_ms: budget.soft_ms,
            hard_time_ms: budget.hard_ms,
        }
    }

    /// Runs the UCI loop until EOF or `quit`.
    pub fn run<R: BufRead, W: Write>(&mut self, reader: R, out: &mut W) -> io::Result<()> {
        for line_res in reader.lines() {
            let line = line_res?;
            if !self.handle_line(&line, out)? {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn uci_session_handles_full_conversation() {
        let tmp_nnue = std::env::temp_dir().join("chess_rs_uci_test_net.cnue");
        std::fs::write(
            &tmp_nnue,
            crate::eval::nnue::NnueNetwork::default().to_bytes(),
        )
        .unwrap();
        let script = format!(
            "\
uci
isready
setoption name Hash value 32
setoption name Threads value 1
setoption name Move Overhead value 5
setoption name OwnBook value true
setoption name BookFile value /nonexistent/book.bin
setoption name BookFile value <empty>
setoption name UCI_Chess960 value false
setoption name UCI_Chess960 value true
setoption name UseNNUE value true
setoption name UseNNUE value false
setoption name EvalFile value /nonexistent/model.cnue
setoption name EvalFile value {}
setoption name SyzygyPath value /tmp
setoption name Clear Hash
setoption name NonExistent value 1
ucinewgame
position startpos moves e2e4 e7e5
d
go perft 1
go depth 2
go movetime 15
go wtime 500 btime 500 winc 10 binc 10
bench 1
badcommand
position startpos moves e2e5
stop
quit
",
            tmp_nnue.display()
        );
        let mut session = UciSession::new();
        let mut out = Vec::new();
        session.run(Cursor::new(script), &mut out).unwrap();
        let _ = std::fs::remove_file(&tmp_nnue);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("id name chess-rs"));
        assert!(text.contains("uciok"));
        assert!(text.contains("readyok"));
        assert!(text.contains("Nodes searched: 29"));
        assert!(text.contains("bestmove "));
        assert!(text.contains("bench depth 1"));
        assert!(text.contains("unknown command"));
        assert!(text.contains("invalid move"));
    }
}
