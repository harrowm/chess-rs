//! Integration tests for standard Polyglot `.bin` opening books and UCI `OwnBook`/`BookFile`.

use std::io::Cursor;
use std::path::Path;

use chess_rs::board::Position;
use chess_rs::board::moves::MoveList;
use chess_rs::engine::Engine;
use chess_rs::engine::book::{BookEntry, OpeningBook};
use chess_rs::search::SearchLimits;
use chess_rs::uci::UciSession;

#[test]
fn uci_loads_polyglot_book_and_plays_instant_book_move() {
    let pos = Position::startpos();
    let e4 = pos.parse_uci_move("e2e4").unwrap();
    let book = OpeningBook::from_entries(vec![BookEntry::for_position(&pos, e4, 500, 0)]);

    let tmp = std::env::temp_dir().join("chess_rs_uci_polyglot.bin");
    std::fs::write(&tmp, book.to_bytes()).unwrap();

    let script = format!(
        "uci\nsetoption name OwnBook value true\nsetoption name BookFile value {}\nposition startpos\ngo movetime 1000\nquit\n",
        tmp.display()
    );
    let mut session = UciSession::new();
    let mut out = Vec::new();
    session.run(Cursor::new(script), &mut out).unwrap();
    let _ = std::fs::remove_file(&tmp);

    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("loaded book"));
    assert!(text.contains("nodes 1 "));
    assert!(text.contains("bestmove e2e4"));
}

#[test]
fn probes_real_gm2001_polyglot_book_when_present() {
    let path = Path::new("testdata/gm2001.bin");
    if !path.exists() {
        if std::env::var("REQUIRE_TEST_DATA").is_ok() {
            panic!("testdata/gm2001.bin missing with REQUIRE_TEST_DATA=1");
        }
        eprintln!("SKIPPED: testdata/gm2001.bin not present (run ./scripts/fetch_book.sh)");
        return;
    }

    let mut eng = Engine::new();
    let count = eng.load_book(path).expect("valid gm2001.bin");
    assert!(
        count > 10_000,
        "expected >10k entries in gm2001.bin, got {count}"
    );

    // Verify instant book hits on classic main lines in gm2001.bin.
    let lines: &[&[&str]] = &[
        &[],
        &["e2e4"],
        &["e2e4", "e7e5"],
        &["e2e4", "c7c5"],
        &["d2d4", "d7d5"],
        &["d2d4", "g8f6", "c2c4"],
    ];
    let mut legal = MoveList::new();
    for &moves in lines {
        let mv_strings: Vec<String> = moves.iter().map(|s| (*s).to_string()).collect();
        eng.set_position(Position::startpos(), &mv_strings).unwrap();
        eng.position().generate_legal(&mut legal);
        let res = eng.search(
            SearchLimits {
                soft_time_ms: Some(1000),
                hard_time_ms: Some(1000),
                ..Default::default()
            },
            |_| {},
        );
        assert!(legal.as_slice().contains(&res.best_move));
        assert_eq!(res.nodes, 1, "expected instant book hit after {moves:?}");
    }
}
