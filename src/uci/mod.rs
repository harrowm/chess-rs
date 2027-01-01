//! Pure UCI protocol session and I/O loop.
//!
//! `UciSession` operates on generic `io::BufRead` / `io::Write` streams so the entire protocol
//! can be tested deterministically in memory, and provides `run_async` for live non-blocking
//! stdin/stdout play (`stop`, `ponderhit`, `go infinite`, and `isready` during search).

pub mod options;
pub mod parser;

use std::io::{self, BufRead, Write};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crate::board::moves::MoveList;
use crate::engine::Engine;
use crate::engine::bench::{DEFAULT_BENCH_DEPTH, run_bench};
use crate::engine::time::TimeManager;
use crate::eval::hce::HceEvaluator;
use crate::search::{
    IterationInfo, PonderState, SearchLimits, SearchResult, format_uci_score, format_uci_wdl,
};
use crate::uci::options::{OptionUpdate, UciOptions};
use crate::uci::parser::{GoParams, UciCommand, parse_command};

/// Stateful UCI handler wrapping an `Engine` and `UciOptions`.
#[derive(Debug, Default)]
pub struct UciSession {
    engine: Engine,
    options: UciOptions,
}

/// Formats one UCI `info` line (optionally including `wdl W D L` when `show_wdl` is enabled).
#[must_use]
pub fn format_info_line(info: &IterationInfo, show_wdl: bool) -> String {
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
    if show_wdl {
        let (w, d, l) = format_uci_wdl(info.score);
        format!(
            "info depth {} score {} wdl {} {} {} nodes {} nps {} hashfull {} time {} pv {}",
            info.depth,
            format_uci_score(info.score),
            w,
            d,
            l,
            info.nodes,
            nps,
            info.hashfull,
            info.elapsed_ms,
            pv_str
        )
    } else {
        format!(
            "info depth {} score {} nodes {} nps {} hashfull {} time {} pv {}",
            info.depth,
            format_uci_score(info.score),
            info.nodes,
            nps,
            info.hashfull,
            info.elapsed_ms,
            pv_str
        )
    }
}

/// Formats the final UCI `bestmove` line (appending `ponder <mv>` whenever a 2nd PV move exists).
#[must_use]
pub fn format_bestmove_line(result: &SearchResult) -> String {
    if let Some(&ponder_mv) = result.pv.get(1)
        && !ponder_mv.is_none()
    {
        format!(
            "bestmove {} ponder {}",
            result.best_move.to_uci(),
            ponder_mv.to_uci()
        )
    } else {
        format!("bestmove {}", result.best_move.to_uci())
    }
}

impl UciSession {
    /// Creates a fresh UCI session.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Processes a single UCI command line synchronously, writing responses to `out`.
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
            UciCommand::Empty | UciCommand::Stop | UciCommand::PonderHit => {}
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
                self.apply_setoption(&name, value.as_deref(), out)?;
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

    fn apply_setoption<W: Write>(
        &mut self,
        name: &str,
        value: Option<&str>,
        out: &mut W,
    ) -> io::Result<()> {
        match self.options.set(name, value) {
            Ok(OptionUpdate::Hash(mb)) => self.engine.set_hash_mb(mb),
            Ok(OptionUpdate::Threads(t)) => self.engine.threads = t,
            Ok(OptionUpdate::MoveOverhead(ms)) => self.engine.move_overhead_ms = ms,
            Ok(OptionUpdate::Ponder(_) | OptionUpdate::UciShowWdl(_)) => {}
            Ok(OptionUpdate::OwnBook(flag)) => self.engine.own_book = flag,
            Ok(OptionUpdate::BookFile(path)) if path.is_empty() || path == "<empty>" => {
                self.engine.clear_book();
            }
            Ok(OptionUpdate::BookFile(path)) => {
                match self.engine.load_book(std::path::Path::new(&path)) {
                    Ok(n) => writeln!(out, "info string loaded book '{path}' ({n} entries)")?,
                    Err(e) => writeln!(out, "info string {e}")?,
                }
            }
            Ok(OptionUpdate::UseNnue(flag)) => self.engine.use_nnue = flag,
            Ok(OptionUpdate::EvalFile(path)) if !path.is_empty() && path != "<empty>" => {
                match crate::eval::nnue::NnueNetwork::from_file(std::path::Path::new(&path)) {
                    Ok(net) => self.engine.nnue.set_network(net),
                    Err(e) => writeln!(out, "info string {e}")?,
                }
            }
            Ok(OptionUpdate::EvalFileSmall(path)) if path.is_empty() || path == "<empty>" => {
                self.engine.nnue.set_small(None);
            }
            Ok(OptionUpdate::EvalFileSmall(path)) => {
                match crate::eval::nnue::SmallNnueNetwork::from_file(std::path::Path::new(&path)) {
                    Ok(small) => self.engine.nnue.set_small(Some(small)),
                    Err(e) => writeln!(out, "info string {e}")?,
                }
            }
            Ok(OptionUpdate::DualNetThreshold(t)) => {
                self.engine.nnue.set_dual_net_threshold(t);
            }
            Ok(OptionUpdate::SyzygyPath(path)) => {
                let (ok, max_pieces) = self.engine.set_syzygy_path(std::path::Path::new(&path));
                if max_pieces > 0 {
                    writeln!(
                        out,
                        "info string loaded Syzygy tablebases from '{path}' (up to {max_pieces} pieces)"
                    )?;
                } else if ok {
                    writeln!(
                        out,
                        "info string SyzygyPath '{path}' set (no .rtbw files found; using built-in 3-piece oracle)"
                    )?;
                }
            }
            Ok(OptionUpdate::SyzygyProbeDepth(d)) => self.engine.syzygy_probe_depth = d,
            Ok(OptionUpdate::EvalFile(_) | OptionUpdate::UciChess960(false)) => {}
            Ok(OptionUpdate::UciChess960(true)) => {
                writeln!(
                    out,
                    "info string Chess960 is not enabled; playing standard chess"
                )?;
            }
            Ok(OptionUpdate::ClearHash) => self.engine.clear_hash(),
            Err(e) => writeln!(out, "info string {e}")?,
        }
        Ok(())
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

        let limits = limits_from_engine(&self.engine, &params, None);
        let show_wdl = self.options.show_wdl;
        let result = self.engine.search(limits, |info| {
            let _ = writeln!(out, "{}", format_info_line(info, show_wdl));
        });
        writeln!(out, "{}", format_bestmove_line(&result))?;
        Ok(())
    }

    /// Runs the UCI loop synchronously until EOF or `quit`.
    pub fn run<R: BufRead, W: Write>(&mut self, reader: R, out: &mut W) -> io::Result<()> {
        for line_res in reader.lines() {
            let line = line_res?;
            if !self.handle_line(&line, out)? {
                break;
            }
        }
        Ok(())
    }

    /// Runs the UCI loop with a non-blocking background search worker so `stop`, `ponderhit`,
    /// `isready`, and `quit` take effect immediately during active searches (`go ponder` / `go infinite`).
    pub fn run_async<R: BufRead, W: Write + Send + 'static>(
        mut self,
        reader: R,
        out: W,
    ) -> io::Result<()> {
        let shared_out = Arc::new(Mutex::new(out));
        let mut active_search: Option<JoinHandle<Engine>> = None;
        let mut active_ponder: Option<Arc<PonderState>> = None;
        let stop_handle = self.engine.stop_handle();
        let mut engine_slot = Some(self.engine);

        let join_active = |active: &mut Option<JoinHandle<Engine>>,
                           ponder: &mut Option<Arc<PonderState>>,
                           slot: &mut Option<Engine>| {
            if let Some(handle) = active.take()
                && let Ok(eng) = handle.join()
            {
                *slot = Some(eng);
            }
            *ponder = None;
        };

        for line_res in reader.lines() {
            let line = line_res?;
            let cmd = match parse_command(&line) {
                Ok(c) => c,
                Err(e) => {
                    write_shared(&shared_out, &format!("info string {e}"));
                    continue;
                }
            };

            match cmd {
                UciCommand::Empty => {}
                UciCommand::IsReady => write_shared(&shared_out, "readyok"),
                UciCommand::Stop => {
                    stop_handle.store(true, std::sync::atomic::Ordering::Release);
                    join_active(&mut active_search, &mut active_ponder, &mut engine_slot);
                }
                UciCommand::PonderHit => {
                    if let Some(ref p) = active_ponder {
                        p.hit();
                    }
                }
                UciCommand::Quit => {
                    stop_handle.store(true, std::sync::atomic::Ordering::Release);
                    join_active(&mut active_search, &mut active_ponder, &mut engine_slot);
                    break;
                }
                UciCommand::Go(params) if params.perft.is_none() => {
                    stop_handle.store(true, std::sync::atomic::Ordering::Release);
                    join_active(&mut active_search, &mut active_ponder, &mut engine_slot);
                    let mut eng = engine_slot.take().unwrap_or_default();
                    let ponder_state = params.ponder.then(|| Arc::new(PonderState::new()));
                    active_ponder = ponder_state.clone();
                    let limits = limits_from_engine(&eng, &params, ponder_state);
                    let show_wdl = self.options.show_wdl;
                    let out_bg = Arc::clone(&shared_out);
                    active_search = Some(thread::spawn(move || {
                        let res = eng.search(limits, |info| {
                            write_shared(&out_bg, &format_info_line(info, show_wdl));
                        });
                        write_shared(&out_bg, &format_bestmove_line(&res));
                        eng
                    }));
                }
                _other => {
                    stop_handle.store(true, std::sync::atomic::Ordering::Release);
                    join_active(&mut active_search, &mut active_ponder, &mut engine_slot);
                    self.engine = engine_slot.take().unwrap_or_default();
                    let mut w = shared_out.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = self.handle_line(&line, &mut *w)?;
                    engine_slot = Some(self.engine);
                }
            }
        }

        stop_handle.store(true, std::sync::atomic::Ordering::Release);
        join_active(&mut active_search, &mut active_ponder, &mut engine_slot);
        Ok(())
    }
}

fn write_shared<W: Write>(out: &Mutex<W>, line: &str) {
    let mut w = out.lock().unwrap_or_else(|e| e.into_inner());
    let _ = writeln!(w, "{line}");
    let _ = w.flush();
}

fn limits_from_engine(
    engine: &Engine,
    params: &GoParams,
    ponder: Option<Arc<PonderState>>,
) -> SearchLimits {
    let mut legal = MoveList::new();
    engine.position().generate_legal(&mut legal);
    let budget = if params.infinite {
        Default::default()
    } else {
        TimeManager::allocate(
            params,
            engine.position().side_to_move(),
            engine.move_overhead_ms,
            legal.len() == 1,
        )
    };
    SearchLimits {
        max_depth: params.depth,
        max_nodes: params.nodes,
        soft_time_ms: budget.soft_ms,
        hard_time_ms: budget.hard_ms,
        ponder,
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Cursor};
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    struct ChannelReader {
        rx: mpsc::Receiver<String>,
        buf: Vec<u8>,
        pos: usize,
    }

    impl io::Read for ChannelReader {
        fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
            if self.pos >= self.buf.len() {
                let Ok(line) = self.rx.recv() else {
                    return Ok(0);
                };
                self.buf = line.into_bytes();
                self.pos = 0;
            }
            let n = (self.buf.len() - self.pos).min(dst.len());
            dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    struct SharedWriter(Arc<Mutex<Vec<u8>>>);

    impl Write for SharedWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn uci_session_handles_full_conversation() {
        let tmp_nnue = std::env::temp_dir().join("chess_rs_uci_test_net.cnue");
        std::fs::write(
            &tmp_nnue,
            crate::eval::nnue::NnueNetwork::default().to_bytes(),
        )
        .unwrap();
        let tmp_small = std::env::temp_dir().join("chess_rs_uci_test_small.cnue");
        let small_net = crate::eval::nnue::SmallNnueNetwork::from_parts(
            vec![[0i16; crate::eval::nnue::SMALL_HIDDEN_SIZE]; crate::eval::nnue::INPUT_FEATURES],
            [0i16; crate::eval::nnue::SMALL_HIDDEN_SIZE],
            [[[0i16; crate::eval::nnue::SMALL_HIDDEN_SIZE]; 2]; crate::eval::nnue::OUTPUT_BUCKETS],
            [0i16; crate::eval::nnue::OUTPUT_BUCKETS],
        );
        std::fs::write(&tmp_small, small_net.to_bytes()).unwrap();
        let script = format!(
            "\
uci
isready
setoption name Hash value 32
setoption name Threads value 1
setoption name Move Overhead value 5
setoption name Ponder value true
setoption name UCI_ShowWDL value true
setoption name OwnBook value true
setoption name BookFile value /nonexistent/book.bin
setoption name BookFile value <empty>
setoption name UCI_Chess960 value false
setoption name UCI_Chess960 value true
setoption name UseNNUE value true
setoption name UseNNUE value false
setoption name EvalFile value /nonexistent/model.cnue
setoption name EvalFile value {}
setoption name EvalFileSmall value /nonexistent/small.cnue
setoption name EvalFileSmall value {}
setoption name DualNetThreshold value 200
setoption name EvalFileSmall value <empty>
setoption name SyzygyPath value /tmp
setoption name SyzygyPath value /nonexistent_syzygy_dir
setoption name SyzygyProbeDepth value 2
setoption name Clear Hash
setoption name NonExistent value 1
ucinewgame
position startpos moves e2e4 e7e5
d
go perft 1
go depth 3
setoption name UCI_ShowWDL value false
go depth 1
go movetime 15
go wtime 500 btime 500 winc 10 binc 10
bench 1
badcommand
position startpos moves e2e5
stop
ponderhit
quit
",
            tmp_nnue.display(),
            tmp_small.display()
        );
        let mut session = UciSession::new();
        let mut out = Vec::new();
        session.run(Cursor::new(script), &mut out).unwrap();
        let _ = std::fs::remove_file(&tmp_nnue);
        let _ = std::fs::remove_file(&tmp_small);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("id name chess-rs"));
        assert!(text.contains("option name Ponder type check default false"));
        assert!(text.contains("option name UCI_ShowWDL type check default false"));
        assert!(text.contains(" wdl "));
        assert!(text.contains("uciok"));
        assert!(text.contains("readyok"));
        assert!(text.contains("Nodes searched: 29"));
        assert!(text.contains("bestmove "));
        assert!(text.contains("bench depth 1"));
        assert!(text.contains("unknown command"));
        assert!(text.contains("invalid move"));
    }

    #[test]
    fn uci_async_handles_ponder_ponderhit_and_stop() {
        let (tx, rx) = mpsc::channel();
        let out_buf = Arc::new(Mutex::new(Vec::new()));
        let writer = SharedWriter(Arc::clone(&out_buf));
        let reader = BufReader::new(ChannelReader {
            rx,
            buf: Vec::new(),
            pos: 0,
        });
        let session = UciSession::new();
        let worker = thread::spawn(move || {
            session.run_async(reader, writer).unwrap();
        });

        let wait_for = |needle: &str| {
            for _ in 0..200 {
                let snap = String::from_utf8(out_buf.lock().unwrap().clone()).unwrap();
                if snap.contains(needle) {
                    return snap;
                }
                thread::sleep(Duration::from_millis(10));
            }
            String::from_utf8(out_buf.lock().unwrap().clone()).unwrap()
        };

        tx.send("\n".into()).unwrap();
        tx.send("ponderhit\n".into()).unwrap();
        tx.send("uci\n".into()).unwrap();
        tx.send("badcmd_async\n".into()).unwrap();
        tx.send("setoption name Hash value 1\n".into()).unwrap();
        tx.send("setoption name UCI_ShowWDL value true\n".into())
            .unwrap();
        tx.send("position startpos moves e2e4 e7e5\n".into())
            .unwrap();
        // Start pondering with short live movetime; must NOT emit bestmove before ponderhit.
        tx.send("go ponder movetime 25\n".into()).unwrap();
        thread::sleep(Duration::from_millis(60));
        tx.send("isready\n".into()).unwrap();
        let snap = wait_for("readyok");
        assert!(snap.contains("readyok"));
        assert!(
            !snap.contains("bestmove "),
            "bestmove must not be sent while still pondering"
        );
        tx.send("ponderhit\n".into()).unwrap();
        let snap2 = wait_for("bestmove ");
        assert!(snap2.contains("bestmove "));
        assert!(snap2.contains(" wdl "));

        // Also test `go infinite` stopped cleanly by `stop`, and mate-in-1 single-move PV.
        tx.send("go infinite\n".into()).unwrap();
        thread::sleep(Duration::from_millis(30));
        tx.send("stop\n".into()).unwrap();
        tx.send("position fen 6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1\n".into())
            .unwrap();
        tx.send("go depth 1\n".into()).unwrap();
        let _ = wait_for("bestmove e1e8");
        tx.send("quit\n".into()).unwrap();
        worker.join().unwrap();

        let final_text = String::from_utf8(out_buf.lock().unwrap().clone()).unwrap();
        assert!(final_text.matches("bestmove ").count() >= 3);

        // Also verify clean EOF exit without explicit `quit` (and ChannelReader EOF path).
        let (tx2, rx2) = mpsc::channel();
        tx2.send("isready\n".into()).unwrap();
        drop(tx2);
        let eof_buf = Arc::new(Mutex::new(Vec::new()));
        UciSession::new()
            .run_async(
                BufReader::new(ChannelReader {
                    rx: rx2,
                    buf: Vec::new(),
                    pos: 0,
                }),
                SharedWriter(Arc::clone(&eof_buf)),
            )
            .unwrap();
        assert!(
            String::from_utf8(eof_buf.lock().unwrap().clone())
                .unwrap()
                .contains("readyok")
        );
    }
}
