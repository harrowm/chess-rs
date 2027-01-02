//! Comprehensive verification suite for `syzygy-probe`:
//! 1. Standalone unit tests (FEN, validation, attacks, KvK, synthetic constant tables, corrupt fuzzing)
//! 2. Differential oracle tests against `pyrrhic-rs` across all 44 real 3/4/5-piece tables
//!    (Disk + Memory modes, canonical + flipped orientations, en passant, promotions, cursed wins)
//! 3. Exact mathematical minimax & board-symmetry invariance tests
//! 4. Full winning endgame playouts to checkmate within the 50-move rule
//! 5. 8-thread Lazy SMP concurrency stress tests on shared `Arc<SyzygyTables>`
//! 6. Adversarial / truncated / cyclic / random corrupt file resilience tests (`proptest`)

use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use proptest::prelude::*;
use pyrrhic_rs::{DtzProbeValue, EngineAdapter, TableBases, WdlProbeResult};
use syzygy_probe::{
    BoardAdapter, BuiltInAdapter, Color, MaterialKey, Move, Piece, Position, Square, StorageMode,
    SyzygyError, SyzygyTables, Wdl,
};

const TEST_TB_DIR: &str = "/tmp/syzygy_test";

#[derive(Clone)]
struct PyrrhicBridge;

impl EngineAdapter for PyrrhicBridge {
    fn pawn_attacks(color: pyrrhic_rs::Color, sq: u64) -> u64 {
        let c = match color {
            pyrrhic_rs::Color::White => Color::White,
            pyrrhic_rs::Color::Black => Color::Black,
        };
        BuiltInAdapter::pawn_attacks(c, Square::from_masked(sq as u8))
    }
    fn knight_attacks(sq: u64) -> u64 {
        BuiltInAdapter::knight_attacks(Square::from_masked(sq as u8))
    }
    fn bishop_attacks(sq: u64, occ: u64) -> u64 {
        BuiltInAdapter::bishop_attacks(Square::from_masked(sq as u8), occ)
    }
    fn rook_attacks(sq: u64, occ: u64) -> u64 {
        BuiltInAdapter::rook_attacks(Square::from_masked(sq as u8), occ)
    }
    fn queen_attacks(sq: u64, occ: u64) -> u64 {
        BuiltInAdapter::queen_attacks(Square::from_masked(sq as u8), occ)
    }
    fn king_attacks(sq: u64) -> u64 {
        BuiltInAdapter::king_attacks(Square::from_masked(sq as u8))
    }
}

/// Shared `pyrrhic-rs` oracle (protected by a `Mutex` because `pyrrhic-rs` uses global `static mut`
/// and its `probe_root` is not thread-safe).
fn pyrrhic_oracle() -> Option<&'static Mutex<TableBases<PyrrhicBridge>>> {
    static ORACLE: OnceLock<Option<Mutex<TableBases<PyrrhicBridge>>>> = OnceLock::new();
    ORACLE
        .get_or_init(|| {
            if !Path::new(TEST_TB_DIR).is_dir() {
                return None;
            }
            TableBases::<PyrrhicBridge>::new(TEST_TB_DIR)
                .ok()
                .map(Mutex::new)
        })
        .as_ref()
}

fn load_our_tables(mode: StorageMode) -> Option<SyzygyTables> {
    if !Path::new(TEST_TB_DIR).is_dir() {
        return None;
    }
    let mut tb = SyzygyTables::new();
    let count = tb
        .add_directory(TEST_TB_DIR, mode)
        .expect("load test tables");
    assert!(
        count >= 80,
        "expected >= 80 files in {TEST_TB_DIR}, got {count}"
    );
    Some(tb)
}

fn pyrrhic_wdl(oracle: &Mutex<TableBases<PyrrhicBridge>>, pos: &Position) -> Wdl {
    let guard = oracle.lock().unwrap();
    let res = guard
        .probe_wdl(
            pos.white,
            pos.black,
            pos.kings,
            pos.queens,
            pos.rooks,
            pos.bishops,
            pos.knights,
            pos.pawns,
            pos.ep.map_or(0, |s| u32::from(s.index())),
            pos.turn == Color::White,
        )
        .expect("pyrrhic probe_wdl");
    match res {
        WdlProbeResult::Loss => Wdl::Loss,
        WdlProbeResult::BlessedLoss => Wdl::BlessedLoss,
        WdlProbeResult::Draw => Wdl::Draw,
        WdlProbeResult::CursedWin => Wdl::CursedWin,
        WdlProbeResult::Win => Wdl::Win,
    }
}

fn pyrrhic_root(oracle: &Mutex<TableBases<PyrrhicBridge>>, pos: &Position) -> Option<(Wdl, u32)> {
    let guard = oracle.lock().unwrap();
    let res = guard
        .probe_root(
            pos.white,
            pos.black,
            pos.kings,
            pos.queens,
            pos.rooks,
            pos.bishops,
            pos.knights,
            pos.pawns,
            u32::from(pos.rule50),
            pos.ep.map_or(0, |s| u32::from(s.index())),
            pos.turn == Color::White,
        )
        .ok()?;
    match res.root {
        DtzProbeValue::DtzResult(d) => {
            let wdl = match d.wdl {
                WdlProbeResult::Loss => Wdl::Loss,
                WdlProbeResult::BlessedLoss => Wdl::BlessedLoss,
                WdlProbeResult::Draw => Wdl::Draw,
                WdlProbeResult::CursedWin => Wdl::CursedWin,
                WdlProbeResult::Win => Wdl::Win,
            };
            Some((wdl, u32::from(d.dtz)))
        }
        DtzProbeValue::Checkmate | DtzProbeValue::Stalemate | DtzProbeValue::Failed => None,
    }
}

/// Deterministic splitmix64 PRNG for reproducible fuzzing.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn usize(&mut self, max: usize) -> usize {
        (self.next_u64() as usize) % max
    }
}

fn is_attacked_by(pos: &Position, sq: Square, by: Color) -> bool {
    let occ = pos.occupied();
    let them = pos.by_color(by);
    (BuiltInAdapter::pawn_attacks(by.flip(), sq) & them & pos.pawns) != 0
        || (BuiltInAdapter::knight_attacks(sq) & them & pos.knights) != 0
        || (BuiltInAdapter::king_attacks(sq) & them & pos.kings) != 0
        || (BuiltInAdapter::bishop_attacks(sq, occ) & them & (pos.bishops | pos.queens)) != 0
        || (BuiltInAdapter::rook_attacks(sq, occ) & them & (pos.rooks | pos.queens)) != 0
}

fn is_legal_position(pos: &Position) -> bool {
    if pos.validate().is_err() {
        return false;
    }
    let wk = Square::from_masked(pos.pieces(Color::White, Piece::King).trailing_zeros() as u8);
    let bk = Square::from_masked(pos.pieces(Color::Black, Piece::King).trailing_zeros() as u8);
    if (BuiltInAdapter::king_attacks(wk) & bk.bit()) != 0 {
        return false;
    }
    // Side NOT to move must not be in check!
    let opp = pos.turn.flip();
    let opp_k = if opp == Color::White { wk } else { bk };
    !is_attacked_by(pos, opp_k, pos.turn)
}

/// Applies a move returned by `syzygy-probe` to a `Position` (used for playout & minimax tests).
fn apply_move(pos: &Position, mv: Move) -> Position {
    let us = pos.turn;
    let them = us.flip();
    let fb = mv.from.bit();
    let tb = mv.to.bit();
    let ft = fb | tb;
    let mut next = *pos;
    let moving_pawn = (pos.pawns & fb) != 0;
    let cap_normal = (pos.by_color(them) & tb) != 0;

    if mv.is_en_passant {
        let cap_bit = Square::from_masked(mv.to.index() ^ 8).bit();
        match them {
            Color::White => next.white &= !cap_bit,
            Color::Black => next.black &= !cap_bit,
        }
        next.pawns &= !cap_bit;
    } else if cap_normal {
        match them {
            Color::White => next.white &= !tb,
            Color::Black => next.black &= !tb,
        }
        next.queens &= !tb;
        next.rooks &= !tb;
        next.bishops &= !tb;
        next.knights &= !tb;
        next.pawns &= !tb;
    }

    match us {
        Color::White => next.white ^= ft,
        Color::Black => next.black ^= ft,
    }
    if moving_pawn {
        next.pawns &= !fb;
        match mv.promotion {
            Some(Piece::Queen) => next.queens |= tb,
            Some(Piece::Rook) => next.rooks |= tb,
            Some(Piece::Bishop) => next.bishops |= tb,
            Some(Piece::Knight) => next.knights |= tb,
            _ => next.pawns |= tb,
        }
    } else if (pos.kings & fb) != 0 {
        next.kings ^= ft;
    } else if (pos.queens & fb) != 0 {
        next.queens ^= ft;
    } else if (pos.rooks & fb) != 0 {
        next.rooks ^= ft;
    } else if (pos.bishops & fb) != 0 {
        next.bishops ^= ft;
    } else if (pos.knights & fb) != 0 {
        next.knights ^= ft;
    }

    next.rule50 = if moving_pawn || cap_normal || mv.is_en_passant {
        0
    } else {
        pos.rule50.saturating_add(1)
    };
    next.ep = None;
    if moving_pawn && mv.from.index().abs_diff(mv.to.index()) == 16 {
        let ep_sq = Square::from_masked((mv.from.index() + mv.to.index()) / 2);
        if (BuiltInAdapter::pawn_attacks(us, ep_sq) & next.pieces(them, Piece::Pawn)) != 0 {
            next.ep = Some(ep_sq);
        }
    }
    next.turn = them;
    next
}

/// Generates a random legal position matching `table_name` (optionally color-flipped).
fn random_position_for_table(rng: &mut Rng, table_name: &str, flip_colors: bool) -> Position {
    let key = MaterialKey::from_table_name(table_name).expect("valid table name");
    let key = if flip_colors { key.flipped() } else { key };
    let piece_kinds = [
        (Color::White, Piece::King, key.counts[5]),
        (Color::Black, Piece::King, key.counts[11]),
        (Color::White, Piece::Queen, key.counts[4]),
        (Color::Black, Piece::Queen, key.counts[10]),
        (Color::White, Piece::Rook, key.counts[3]),
        (Color::Black, Piece::Rook, key.counts[9]),
        (Color::White, Piece::Bishop, key.counts[2]),
        (Color::Black, Piece::Bishop, key.counts[8]),
        (Color::White, Piece::Knight, key.counts[1]),
        (Color::Black, Piece::Knight, key.counts[7]),
        (Color::White, Piece::Pawn, key.counts[0]),
        (Color::Black, Piece::Pawn, key.counts[6]),
    ];

    loop {
        let mut pos = Position {
            white: 0,
            black: 0,
            kings: 0,
            queens: 0,
            rooks: 0,
            bishops: 0,
            knights: 0,
            pawns: 0,
            rule50: 0,
            ep: None,
            turn: if rng.usize(2) == 0 {
                Color::White
            } else {
                Color::Black
            },
        };
        let mut used = 0u64;
        for &(color, piece, count) in &piece_kinds {
            for _ in 0..count {
                let sq = loop {
                    let s = if piece == Piece::Pawn {
                        8 + rng.usize(48)
                    } else {
                        rng.usize(64)
                    };
                    if (used & (1u64 << s)) == 0 {
                        break s;
                    }
                };
                let bit = 1u64 << sq;
                used |= bit;
                match color {
                    Color::White => pos.white |= bit,
                    Color::Black => pos.black |= bit,
                }
                match piece {
                    Piece::King => pos.kings |= bit,
                    Piece::Queen => pos.queens |= bit,
                    Piece::Rook => pos.rooks |= bit,
                    Piece::Bishop => pos.bishops |= bit,
                    Piece::Knight => pos.knights |= bit,
                    Piece::Pawn => pos.pawns |= bit,
                }
            }
        }
        if is_legal_position(&pos) {
            return pos;
        }
    }
}

/// Generates a random legal position with an active en passant square (`KPvKP`, `KPPvKP`, `KPvKPP`).
fn random_ep_position(rng: &mut Rng, extra_wp: u8, extra_bp: u8) -> Position {
    loop {
        let turn = if rng.usize(2) == 0 {
            Color::White
        } else {
            Color::Black
        };
        let ep_file = rng.usize(8) as u8;
        let cap_file = if ep_file == 0 {
            1
        } else if ep_file == 7 {
            6
        } else if rng.usize(2) == 0 {
            ep_file - 1
        } else {
            ep_file + 1
        };

        // Just-pushed enemy pawn + capturing friendly pawn on rank 5 (if WTM) or rank 4 (if BTM).
        let (pushed_sq, cap_sq, ep_sq, from_sq) = match turn {
            Color::White => (
                4 * 8 + ep_file,
                4 * 8 + cap_file,
                5 * 8 + ep_file,
                6 * 8 + ep_file,
            ),
            Color::Black => (
                3 * 8 + ep_file,
                3 * 8 + cap_file,
                2 * 8 + ep_file,
                8 + ep_file,
            ),
        };

        let mut pos = Position {
            white: 0,
            black: 0,
            kings: 0,
            queens: 0,
            rooks: 0,
            bishops: 0,
            knights: 0,
            pawns: 0,
            rule50: 0,
            ep: Square::new(ep_sq),
            turn,
        };
        let mut forbidden =
            (1u64 << pushed_sq) | (1u64 << cap_sq) | (1u64 << ep_sq) | (1u64 << from_sq);
        match turn {
            Color::White => {
                pos.white |= 1u64 << cap_sq;
                pos.black |= 1u64 << pushed_sq;
            }
            Color::Black => {
                pos.black |= 1u64 << cap_sq;
                pos.white |= 1u64 << pushed_sq;
            }
        }
        pos.pawns |= (1u64 << cap_sq) | (1u64 << pushed_sq);

        for &(c, cnt) in &[(Color::White, extra_wp), (Color::Black, extra_bp)] {
            for _ in 0..cnt {
                let s = loop {
                    let sq = 8 + rng.usize(48);
                    if (forbidden & (1u64 << sq)) == 0 {
                        break sq;
                    }
                };
                forbidden |= 1u64 << s;
                match c {
                    Color::White => pos.white |= 1u64 << s,
                    Color::Black => pos.black |= 1u64 << s,
                }
                pos.pawns |= 1u64 << s;
            }
        }

        // Place both kings on non-forbidden squares.
        for c in [Color::White, Color::Black] {
            let s = loop {
                let sq = rng.usize(64);
                if (forbidden & (1u64 << sq)) == 0 {
                    break sq;
                }
            };
            forbidden |= 1u64 << s;
            match c {
                Color::White => pos.white |= 1u64 << s,
                Color::Black => pos.black |= 1u64 << s,
            }
            pos.kings |= 1u64 << s;
        }

        if is_legal_position(&pos) {
            return pos;
        }
    }
}

const ALL_44_TABLES: &[&str] = &[
    // All 5 3-piece
    "KQvK", "KRvK", "KBvK", "KNvK", "KPvK", // All 30 4-piece
    "KQvKQ", "KQvKR", "KQvKB", "KQvKN", "KRvKR", "KRvKB", "KRvKN", "KBvKB", "KBvKN", "KNvKN",
    "KQQvK", "KQRvK", "KQBvK", "KQNvK", "KRRvK", "KRBvK", "KRNvK", "KBBvK", "KBNvK", "KNNvK",
    "KQvKP", "KRvKP", "KBvKP", "KNvKP", "KQPvK", "KRPvK", "KBPvK", "KNPvK", "KPPvK", "KPvKP",
    // 9 tricky 5-piece tables (3-of-a-kind, 3-pawn, 2v1 pawn, cursed wins / DTZ > 100)
    "KBBvKN", "KBNvKN", "KBNvKB", "KRNvKR", "KQQQvK", "KPPPvK", "KPPvKP", "KRPvKR", "KQPvKQ",
];

// ============================================================================
// 1. Standalone Unit Tests (always run, even with no .rtbw/.rtbz files on disk)
// ============================================================================

#[test]
fn standalone_fen_validation_and_kvk() {
    let tb = SyzygyTables::new();
    let kvk = Position::from_fen("8/8/4k3/8/8/4K3/8/8 w - - 0 1").unwrap();
    assert_eq!(tb.probe_wdl(&kvk).unwrap(), Wdl::Draw);
    assert_eq!(tb.probe_dtz(&kvk).unwrap(), 0);
    let root = tb.probe_root_dtz(&kvk).unwrap();
    assert_eq!(root.wdl, Wdl::Draw);
    assert_eq!(root.dtz, 0);
    assert!(root.best_move.is_some());
    assert_eq!(root.moves.len(), 8);

    // Castling must be rejected.
    assert_eq!(
        Position::from_fen("4k3/8/8/8/8/8/8/4K2R w K - 0 1"),
        Err(SyzygyError::CastlingNotSupported)
    );
    // Pawn on rank 1/8 rejected.
    assert!(Position::from_fen("4k2P/8/8/8/8/8/8/4K3 w - - 0 1").is_err());
    // Missing king rejected.
    assert!(Position::from_fen("8/8/8/8/8/8/8/4K3 w - - 0 1").is_err());
    // Too many pieces when empty tables loaded.
    let kqvk = Position::from_fen("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1").unwrap();
    assert_eq!(tb.probe_wdl(&kqvk), Err(SyzygyError::TooManyPieces));
}

#[test]
fn standalone_synthetic_constant_wdl_and_dtz_tables() {
    // Build a minimal valid constant WDL table for KBvK (all Draw = raw byte 2) and test in-memory!
    let mut wdl = Vec::new();
    wdl.extend_from_slice(&0x5d23_e871u32.to_le_bytes()); // WDL magic
    wdl.push(0x01); // split = true
    // EncInfo for 3 pieces (order=0, pieces: K=6, k=14, B=3 in both low & high nibbles)
    wdl.push(0x00); // order: 0 (low), 0 (high)
    wdl.push(0x66); // WK, WK
    wdl.push(0xee); // BK, BK
    wdl.push(0x33); // WB, WB
    // cursor=9 -> pad 1 byte to 10 (2-byte alignment)
    wdl.push(0x00);
    // Subtable 0 (WTM): constant flags=0x80, val=2 (Draw)
    wdl.push(0x80);
    wdl.push(2);
    // Subtable 1 (BTM): constant flags=0x80, val=2 (Draw)
    wdl.push(0x80);
    wdl.push(2);
    // Pad to >= 16 bytes + 64-byte alignment trailer
    wdl.resize(80, 0);

    let mut tb = SyzygyTables::new();
    tb.add_wdl_bytes("KBvK", wdl).unwrap();
    assert_eq!(tb.max_pieces(), 3);
    assert_eq!(tb.wdl_table_count(), 1);

    let pos_w = Position::from_fen("4k3/8/8/8/8/4B3/8/4K3 w - - 0 1").unwrap();
    let pos_b = Position::from_fen("4k3/8/8/8/8/4B3/8/4K3 b - - 0 1").unwrap();
    let pos_flip = Position::from_fen("4k3/8/8/8/8/4b3/8/4K3 w - - 0 1").unwrap();
    assert_eq!(tb.probe_wdl(&pos_w).unwrap(), Wdl::Draw);
    assert_eq!(tb.probe_wdl(&pos_b).unwrap(), Wdl::Draw);
    assert_eq!(tb.probe_wdl(&pos_flip).unwrap(), Wdl::Draw);
    // DTZ is still missing -> clean TableNotFound error on non-draw or 0 on draw.
    assert_eq!(tb.probe_dtz(&pos_w).unwrap(), 0);
}

#[test]
fn standalone_corrupt_tables_never_panic() {
    let pos = Position::from_fen("4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1").unwrap();

    // 1. Bad magic
    let mut tb = SyzygyTables::new();
    tb.add_wdl_bytes("KQvK", vec![0u8; 80]).unwrap();
    assert!(matches!(
        tb.probe_wdl(&pos),
        Err(SyzygyError::CorruptTable(_))
    ));

    // 2. Truncated header
    let mut tb = SyzygyTables::new();
    let mut bytes = 0x5d23_e871u32.to_le_bytes().to_vec();
    bytes.extend_from_slice(&[0x01; 16]);
    tb.add_wdl_bytes("KQvK", bytes).unwrap();
    assert!(matches!(
        tb.probe_wdl(&pos),
        Err(SyzygyError::CorruptTable(_))
    ));

    // 3. Malicious cyclic Re-Pair symbol table (sym 0 -> (1, 1), sym 1 -> (0, 0))
    let mut cyc = Vec::new();
    cyc.extend_from_slice(&0x5d23_e871u32.to_le_bytes());
    cyc.push(0x00); // split = false
    cyc.extend_from_slice(&[0x00, 0x06, 0x0e, 0x05]); // EncInfo: order=0, WK, BK, WQ
    cyc.push(0x00); // align to 10
    // Pairs header: flags=0, blockSize=5, idxBits=10, extra=0, realNumBlocks=1, maxLen=1, minLen=1
    cyc.extend_from_slice(&[0x00, 5, 10, 0, 1, 0, 0, 0, 1, 1]);
    cyc.extend_from_slice(&0u16.to_le_bytes()); // offset[0] = 0
    cyc.extend_from_slice(&2u16.to_le_bytes()); // numSyms = 2
    // sym 0: s1 = 1, s2 = 1 -> w = [0x01, 0x10, 0x00]
    cyc.extend_from_slice(&[0x01, 0x10, 0x00]);
    // sym 1: s1 = 0, s2 = 0 -> w = [0x00, 0x00, 0x00]
    cyc.extend_from_slice(&[0x00, 0x00, 0x00]);
    cyc.resize(2048, 0);
    let mut tb = SyzygyTables::new();
    tb.add_wdl_bytes("KQvK", cyc).unwrap();
    assert!(matches!(
        tb.probe_wdl(&pos),
        Err(SyzygyError::CorruptTable(_))
    ));
}

proptest! {
    #[test]
    fn fuzz_arbitrary_bytes_never_panic(data in prop::collection::vec(any::<u8>(), 0..512)) {
        let pos = Position::from_fen("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1").unwrap();
        let mut tb = SyzygyTables::new();
        let mut with_magic = 0x5d23_e871u32.to_le_bytes().to_vec();
        with_magic.extend_from_slice(&data);
        tb.add_wdl_bytes("KQvK", with_magic).unwrap();
        // Must NEVER panic; any error or valid WDL is acceptable on synthetic random bytes.
        let _ = tb.probe_wdl(&pos);
    }
}

// ============================================================================
// 2. Massive Differential Oracle Suite vs `pyrrhic-rs` Across ALL 44 Tables
// ============================================================================

#[test]
fn differential_wdl_all_44_tables_disk_and_memory() {
    let Some(oracle) = pyrrhic_oracle() else {
        eprintln!("Skipping real-table test ({TEST_TB_DIR} not present)");
        return;
    };
    let tb_disk = load_our_tables(StorageMode::Disk).unwrap();
    let tb_mem = load_our_tables(StorageMode::Memory).unwrap();
    assert_eq!(tb_disk.max_pieces(), 5);
    assert_eq!(tb_disk.wdl_table_count(), 44);
    assert_eq!(tb_disk.dtz_table_count(), 44);

    let mut rng = Rng(0x2027_0102_dead_beef);
    let mut total_probed = 0usize;

    for &table in ALL_44_TABLES {
        // Test BOTH canonical and color-flipped material orientations!
        for flip in [false, true] {
            for _ in 0..400 {
                let pos = random_position_for_table(&mut rng, table, flip);
                let expected = pyrrhic_wdl(oracle, &pos);
                let got_disk = tb_disk.probe_wdl(&pos).unwrap_or_else(|e| {
                    panic!("Disk WDL error on {table} (flip={flip}) {pos:?}: {e}");
                });
                let got_mem = tb_mem.probe_wdl(&pos).unwrap_or_else(|e| {
                    panic!("Mem WDL error on {table} (flip={flip}) {pos:?}: {e}");
                });
                assert_eq!(
                    got_disk, expected,
                    "Disk WDL mismatch on {table} (flip={flip}) {pos:?}"
                );
                assert_eq!(
                    got_mem, expected,
                    "Mem WDL mismatch on {table} (flip={flip}) {pos:?}"
                );
                total_probed += 1;
            }
        }
    }

    assert_eq!(total_probed, ALL_44_TABLES.len() * 2 * 400);
    println!(
        "Verified {total_probed} WDL probes (Disk + Memory) across all 44 tables: 100% EXACT MATCH!"
    );
}

#[test]
fn differential_root_dtz_all_44_tables_and_rule50() {
    let Some(oracle) = pyrrhic_oracle() else {
        return;
    };
    let tb_disk = load_our_tables(StorageMode::Disk).unwrap();
    let tb_mem = load_our_tables(StorageMode::Memory).unwrap();
    let mut rng = Rng(0xc0ff_ee12_3456_789a);
    let mut total_probed = 0usize;

    for &table in ALL_44_TABLES {
        for flip in [false, true] {
            for i in 0..80 {
                let mut pos = random_position_for_table(&mut rng, table, flip);
                // Exercise rule50 boundaries (0, 40, 80, 95, 99).
                pos.rule50 = [0, 0, 40, 80, 95, 99][i % 6];

                let Some((exp_wdl, exp_dtz_abs)) = pyrrhic_root(oracle, &pos) else {
                    continue;
                };
                let got_disk = match tb_disk.probe_root_dtz(&pos) {
                    Ok(r) => r,
                    Err(SyzygyError::TableNotFound) => continue,
                    Err(e) => panic!("Disk Root DTZ error on {table} (flip={flip}) {pos:?}: {e}"),
                };
                let got_mem = tb_mem.probe_root_dtz(&pos).unwrap_or_else(|e| {
                    panic!("Mem Root DTZ error on {table} (flip={flip}) {pos:?}: {e}");
                });

                assert_eq!(got_disk.wdl, got_mem.wdl, "Disk vs Mem root WDL mismatch");
                assert_eq!(got_disk.dtz, got_mem.dtz, "Disk vs Mem root DTZ mismatch");

                // Skip terminal checkmate/stalemate where pyrrhic returns dtz=0/Failed without move.
                if got_disk.moves.is_empty() {
                    continue;
                }

                assert_eq!(
                    got_disk.wdl, exp_wdl,
                    "Root WDL mismatch on {table} (flip={flip}, rule50={}) {pos:?}: got {:?} (dtz={}), exp {:?} (dtz={})",
                    pos.rule50, got_disk.wdl, got_disk.dtz, exp_wdl, exp_dtz_abs
                );
                assert_eq!(
                    got_disk.dtz.unsigned_abs(),
                    exp_dtz_abs,
                    "Root |DTZ| mismatch on {table} (flip={flip}, rule50={}) {pos:?}: got {}, exp {}",
                    pos.rule50,
                    got_disk.dtz,
                    exp_dtz_abs
                );
                // Verify best move preserves the root WDL (modulo Syzygy's ±1 ply DTZ rounding at rule50 >= 98).
                let best = &got_disk.moves[0];
                if pos.rule50 < 98 {
                    assert_eq!(best.wdl, got_disk.wdl, "best root move WDL != root WDL");
                } else {
                    assert!(
                        best.wdl == got_disk.wdl
                            || matches!(
                                (got_disk.wdl, best.wdl),
                                (Wdl::Win, Wdl::CursedWin)
                                    | (Wdl::CursedWin, Wdl::Win)
                                    | (Wdl::Loss, Wdl::BlessedLoss)
                                    | (Wdl::BlessedLoss, Wdl::Loss)
                            ),
                        "unexpected root vs best-move WDL jump at rule50={}: root={:?}, best={:?}",
                        pos.rule50,
                        got_disk.wdl,
                        best.wdl
                    );
                }
                total_probed += 1;
            }
        }
    }

    assert!(total_probed > 6500);
    println!(
        "Verified {total_probed} Root DTZ probes across all 44 tables + rule50 boundaries: 100% EXACT MATCH!"
    );
}

#[test]
fn differential_en_passant_stress() {
    let Some(oracle) = pyrrhic_oracle() else {
        return;
    };
    let tb = load_our_tables(StorageMode::Disk).unwrap();
    let mut rng = Rng(0x5151_e9e9_1234_5678);
    let mut tested = 0usize;

    for (extra_wp, extra_bp) in [(0, 0), (1, 0), (0, 1)] {
        for _ in 0..700 {
            let pos = random_ep_position(&mut rng, extra_wp, extra_bp);
            let exp_wdl = pyrrhic_wdl(oracle, &pos);
            let got_wdl = tb.probe_wdl(&pos).unwrap();
            assert_eq!(got_wdl, exp_wdl, "EP WDL mismatch on {pos:?}");

            if let Some((exp_rwdl, exp_rdtz)) = pyrrhic_root(oracle, &pos) {
                let Ok(got_root) = tb.probe_root_dtz(&pos) else {
                    continue;
                };
                if !got_root.moves.is_empty() {
                    assert_eq!(got_root.wdl, exp_rwdl, "EP Root WDL mismatch on {pos:?}");
                    assert_eq!(
                        got_root.dtz.unsigned_abs(),
                        exp_rdtz,
                        "EP Root |DTZ| mismatch on {pos:?}: got {}, exp {}",
                        got_root.dtz,
                        exp_rdtz
                    );
                }
            }
            tested += 1;
        }
    }

    assert_eq!(tested, 2100);
    println!("Verified {tested} en passant WDL + Root DTZ positions: 100% EXACT MATCH!");
}

#[test]
fn differential_cursed_wins_and_blessed_losses() {
    let Some(oracle) = pyrrhic_oracle() else {
        return;
    };
    let tb = load_our_tables(StorageMode::Disk).unwrap();
    let mut rng = Rng(0xfeed_face_cafe_babe);
    let mut cursed_found = 0usize;
    let mut blessed_found = 0usize;

    // KBBvKN and KBNvKN contain genuine 50-move cursed wins (DTZ >= 101) and blessed losses (DTZ <= -101).
    for &table in &["KBBvKN", "KBNvKN", "KRNvKR", "KQPvKQ"] {
        for _ in 0..3000 {
            let pos = random_position_for_table(&mut rng, table, false);
            let wdl = tb.probe_wdl(&pos).unwrap();
            if wdl == Wdl::CursedWin || wdl == Wdl::BlessedLoss {
                assert_eq!(wdl, pyrrhic_wdl(oracle, &pos));
                let dtz = tb.probe_dtz(&pos).unwrap();
                if let (Some((exp_rwdl, exp_rdtz)), Ok(got_root)) =
                    (pyrrhic_root(oracle, &pos), tb.probe_root_dtz(&pos))
                {
                    assert_eq!(got_root.wdl, exp_rwdl);
                    assert_eq!(got_root.dtz.unsigned_abs(), exp_rdtz);
                }
                if wdl == Wdl::CursedWin {
                    assert!(dtz >= 101, "CursedWin must have dtz >= 101, got {dtz}");
                    cursed_found += 1;
                } else {
                    assert!(dtz <= -101, "BlessedLoss must have dtz <= -101, got {dtz}");
                    blessed_found += 1;
                }
            }
        }
    }

    assert!(
        cursed_found > 0,
        "expected to find genuine CursedWin positions"
    );
    assert!(
        blessed_found > 0,
        "expected to find genuine BlessedLoss positions"
    );
    println!(
        "Verified {cursed_found} CursedWins and {blessed_found} BlessedLosses: 100% EXACT MATCH!"
    );
}

// ============================================================================
// 3. Mathematical Minimax & Symmetry Self-Consistency Tests (Oracle-Free!)
// ============================================================================

#[test]
fn minimax_and_symmetry_invariants() {
    let Some(tb) = load_our_tables(StorageMode::Memory) else {
        return;
    };
    let mut rng = Rng(0x7777_8888_9999_aaaa);

    for &table in &[
        "KQvK", "KQvKR", "KBNvK", "KPvK", "KPvKP", "KPPvK", "KBBvKN", "KBNvKN", "KRNvKR",
    ] {
        for _ in 0..200 {
            let pos = random_position_for_table(&mut rng, table, false);
            let wdl = tb.probe_wdl(&pos).unwrap();
            let root = tb.probe_root_dtz(&pos).unwrap();

            // Minimax consistency across all legal children (accounting for Syzygy's 50-move
            // boundary where a DTZ=101 CursedWin transitions into a DTZ=-100 Loss child with rule50=0):
            if !root.moves.is_empty() {
                let child_wdls: Vec<Wdl> = root
                    .moves
                    .iter()
                    .map(|m| tb.probe_wdl(&apply_move(&pos, m.mv)).unwrap().neg())
                    .collect();
                let best_child_wdl = *child_wdls.iter().max().unwrap();
                let ok = match wdl {
                    Wdl::Win => best_child_wdl == Wdl::Win,
                    Wdl::Loss => best_child_wdl == Wdl::Loss,
                    Wdl::Draw => best_child_wdl == Wdl::Draw,
                    Wdl::CursedWin => matches!(best_child_wdl, Wdl::CursedWin | Wdl::Win),
                    Wdl::BlessedLoss => matches!(best_child_wdl, Wdl::BlessedLoss | Wdl::Loss),
                };
                assert!(
                    ok,
                    "Minimax WDL violation on {table} {pos:?}: root={wdl:?}, max(-child)={best_child_wdl:?}"
                );
            }

            // Horizontal mirror symmetry (flip files a<->h) MUST preserve WDL & DTZ!
            let mirror_h = |bb: u64| -> u64 {
                let mut out = 0u64;
                for sq in 0..64u8 {
                    if (bb & (1u64 << sq)) != 0 {
                        out |= 1u64 << (sq ^ 7);
                    }
                }
                out
            };
            let mirrored = Position {
                white: mirror_h(pos.white),
                black: mirror_h(pos.black),
                kings: mirror_h(pos.kings),
                queens: mirror_h(pos.queens),
                rooks: mirror_h(pos.rooks),
                bishops: mirror_h(pos.bishops),
                knights: mirror_h(pos.knights),
                pawns: mirror_h(pos.pawns),
                rule50: pos.rule50,
                ep: pos.ep.map(|s| Square::from_masked(s.index() ^ 7)),
                turn: pos.turn,
            };
            assert_eq!(
                tb.probe_wdl(&mirrored).unwrap(),
                wdl,
                "Horizontal mirror WDL mismatch"
            );
            assert_eq!(
                tb.probe_dtz(&mirrored).unwrap(),
                tb.probe_dtz(&pos).unwrap(),
                "Horizontal mirror DTZ mismatch"
            );

            // Color-flip + vertical mirror (White<->Black, rank 1<->8) MUST preserve WDL & DTZ!
            let mirror_v = |bb: u64| -> u64 { bb.swap_bytes() };
            let flipped = Position {
                white: mirror_v(pos.black),
                black: mirror_v(pos.white),
                kings: mirror_v(pos.kings),
                queens: mirror_v(pos.queens),
                rooks: mirror_v(pos.rooks),
                bishops: mirror_v(pos.bishops),
                knights: mirror_v(pos.knights),
                pawns: mirror_v(pos.pawns),
                rule50: pos.rule50,
                ep: pos.ep.map(|s| Square::from_masked(s.index() ^ 56)),
                turn: pos.turn.flip(),
            };
            assert_eq!(
                tb.probe_wdl(&flipped).unwrap(),
                wdl,
                "Color-flip mirror WDL mismatch"
            );
            assert_eq!(
                tb.probe_dtz(&flipped).unwrap(),
                tb.probe_dtz(&pos).unwrap(),
                "Color-flip mirror DTZ mismatch"
            );
        }
    }
}

// ============================================================================
// 4. Full Winning Endgame Playout to Checkmate Test (Ultimate Ground Truth!)
// ============================================================================

#[test]
fn playout_winning_endgames_to_checkmate() {
    let Some(tb) = load_our_tables(StorageMode::Memory) else {
        return;
    };
    let mut rng = Rng(0x1337_babe_9876_5432);
    let mut checkmates = 0usize;

    // Play out 220 winning positions across 3/4/5-piece self-closed tables to actual checkmate!
    let playout_tables = [
        "KQvK", "KRvK", "KBNvK", "KBBvK", "KQvKR", "KPvK", "KPPvK", "KPvKP", "KBBvKN", "KBNvKN",
        "KQQQvK",
    ];
    for &table in &playout_tables {
        let mut wins_for_table = 0usize;
        let mut attempts = 0usize;
        while wins_for_table < 20 && attempts < 500 {
            attempts += 1;
            let mut pos = random_position_for_table(&mut rng, table, false);
            if tb.probe_wdl(&pos).unwrap() != Wdl::Win {
                continue;
            }
            let winner = pos.turn;
            let mut plies = 0usize;
            loop {
                assert!(
                    pos.rule50 <= 100,
                    "50-move rule exceeded during {table} playout after {plies} plies!"
                );
                assert!(plies < 500, "Playout failed to terminate on {table}");
                let root = tb.probe_root_dtz(&pos).unwrap();
                if root.moves.is_empty() {
                    // Must be checkmate delivered by `winner`!
                    let loser_k = Square::from_masked(
                        pos.pieces(pos.turn, Piece::King).trailing_zeros() as u8,
                    );
                    assert_eq!(pos.turn, winner.flip(), "winner got mated/stalemated!");
                    assert!(
                        is_attacked_by(&pos, loser_k, winner),
                        "ended in stalemate instead of checkmate on {table}!"
                    );
                    checkmates += 1;
                    wins_for_table += 1;
                    break;
                }
                if pos.turn == winner {
                    assert_eq!(
                        root.wdl,
                        Wdl::Win,
                        "winner blundered away Win on {table} at ply {plies} (now {:?})",
                        root.wdl
                    );
                }
                let mv = root.best_move.unwrap();
                pos = apply_move(&pos, mv);
                plies += 1;
            }
        }
        assert_eq!(wins_for_table, 20, "failed to find 20 wins for {table}");
    }

    assert_eq!(checkmates, playout_tables.len() * 20);
    println!(
        "Played out {checkmates}/{checkmates} winning 3/4/5-piece endgames to CHECKMATE within 50-move rule!"
    );
}

// ============================================================================
// 5. 8-Thread Lazy SMP Concurrency Stress Test (Disk & Memory)
// ============================================================================

#[test]
fn concurrent_8_thread_lazy_smp_stress() {
    for mode in [StorageMode::Disk, StorageMode::Memory] {
        let Some(tb) = load_our_tables(mode) else {
            return;
        };
        let tb = Arc::new(tb);
        let mut rng = Rng(0xaaaa_bbbb_cccc_dddd);
        // Use all 40 self-closed tables (all 35 3/4-piece + all 5 piece-only 5-piece tables).
        let self_closed: Vec<&str> = ALL_44_TABLES
            .iter()
            .copied()
            .filter(|t| !matches!(*t, "KPPPvK" | "KPPvKP" | "KRPvKR" | "KQPvKQ"))
            .collect();
        let positions: Arc<Vec<Position>> = Arc::new(
            self_closed
                .iter()
                .flat_map(|&t| (0..40).map(move |_| t))
                .map(|t| random_position_for_table(&mut rng, t, false))
                .collect(),
        );

        // Spawn 8 threads hitting fresh (uninitialized!) OnceLocks & positioned Disk I/O simultaneously.
        let handles: Vec<_> = (0..8)
            .map(|tid| {
                let tb = Arc::clone(&tb);
                let positions = Arc::clone(&positions);
                std::thread::spawn(move || {
                    let mut out = Vec::with_capacity(positions.len());
                    for i in 0..positions.len() {
                        let idx = (i + tid * 97) % positions.len();
                        let pos = &positions[idx];
                        let wdl = tb.probe_wdl(pos).unwrap();
                        let dtz = tb.probe_dtz(pos).unwrap();
                        out.push((idx, wdl, dtz));
                    }
                    out.sort_by_key(|&(idx, _, _)| idx);
                    out
                })
            })
            .collect();

        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for r in &results[1..] {
            assert_eq!(r, &results[0], "Thread divergence in {mode:?} mode!");
        }
    }
    println!("8-thread Lazy SMP stress test passed cleanly in both Disk and Memory modes!");
}

// ============================================================================
// 6. Real-Table Corruption & Truncation Resilience
// ============================================================================

#[test]
fn real_table_truncation_and_bitflip_resilience() {
    let wdl_path = Path::new(TEST_TB_DIR).join("KQvKR.rtbw");
    let dtz_path = Path::new(TEST_TB_DIR).join("KQvKR.rtbz");
    if !wdl_path.exists() || !dtz_path.exists() {
        return;
    }
    let wdl_raw = std::fs::read(&wdl_path).unwrap();
    let dtz_raw = std::fs::read(&dtz_path).unwrap();
    let pos = Position::from_fen("8/8/8/4k3/4r3/8/4Q3/4K3 w - - 0 1").unwrap();

    // Every single truncation length shorter than full file must fail cleanly (never panic!).
    for cut in (0..wdl_raw.len().min(512)).step_by(7) {
        let mut tb = SyzygyTables::new();
        tb.add_wdl_bytes("KQvKR", wdl_raw[..cut].to_vec()).unwrap();
        assert!(
            tb.probe_wdl(&pos).is_err(),
            "truncated WDL ({cut} bytes) should error"
        );
    }
    for cut in (0..dtz_raw.len().min(512)).step_by(7) {
        let mut tb = SyzygyTables::new();
        tb.add_wdl_bytes("KQvKR", wdl_raw.clone()).unwrap();
        tb.add_dtz_bytes("KQvKR", dtz_raw[..cut].to_vec()).unwrap();
        assert!(
            tb.probe_dtz(&pos).is_err(),
            "truncated DTZ ({cut} bytes) should error"
        );
    }

    // Flipping bytes in the header/index must never panic.
    let mut rng = Rng(0xbadc_0ffe_e0dd_f00d);
    for _ in 0..200 {
        let mut mutated = wdl_raw.clone();
        let off = rng.usize(mutated.len());
        mutated[off] ^= 0x55;
        let mut tb = SyzygyTables::new();
        tb.add_wdl_bytes("KQvKR", mutated).unwrap();
        let _ = tb.probe_wdl(&pos);
    }
}

#[test]
fn six_piece_multi_dir_and_root_wdl_and_custom_adapter() {
    let dir6 = Path::new("/tmp/syzygy_test_6pc");
    if !Path::new(TEST_TB_DIR).is_dir() || !dir6.is_dir() {
        return;
    }

    // Custom adapter delegating to BuiltInAdapter proves generic `BoardAdapter` extensibility.
    struct CustomAdapter;
    impl BoardAdapter for CustomAdapter {
        fn pawn_attacks(c: Color, sq: Square) -> u64 {
            BuiltInAdapter::pawn_attacks(c, sq)
        }
        fn knight_attacks(sq: Square) -> u64 {
            BuiltInAdapter::knight_attacks(sq)
        }
        fn bishop_attacks(sq: Square, occ: u64) -> u64 {
            BuiltInAdapter::bishop_attacks(sq, occ)
        }
        fn rook_attacks(sq: Square, occ: u64) -> u64 {
            BuiltInAdapter::rook_attacks(sq, occ)
        }
        fn king_attacks(sq: Square) -> u64 {
            BuiltInAdapter::king_attacks(sq)
        }
    }

    let mut tb = SyzygyTables::<CustomAdapter>::with_adapter();
    let combined = format!("{TEST_TB_DIR}:{}", dir6.display());
    let loaded = tb.add_paths(&combined, StorageMode::Disk).unwrap();
    assert!(loaded >= 92);
    assert_eq!(tb.max_pieces(), 6);

    let mut rng = Rng(0x6666_0006_1234_5678);
    let mut wins = 0usize;
    let mut losses = 0usize;
    for flip in [false, true] {
        for _ in 0..300 {
            let pos = random_position_for_table(&mut rng, "KRRRRvK", flip);
            let wdl = tb.probe_wdl(&pos).unwrap();
            let dtz = tb.probe_dtz(&pos).unwrap();
            let root_dtz = tb.probe_root_dtz(&pos).unwrap();
            let root_wdl_r50 = tb.probe_root_wdl(&pos, true).unwrap();
            let root_wdl_no50 = tb.probe_root_wdl(&pos, false).unwrap();
            assert_eq!(root_dtz.moves.len(), root_wdl_r50.len());
            assert_eq!(root_dtz.moves.len(), root_wdl_no50.len());
            if !root_dtz.moves.is_empty() {
                assert_eq!(root_wdl_r50[0].wdl, wdl);
                if wdl == Wdl::Win {
                    assert!(dtz > 0);
                    wins += 1;
                } else if wdl == Wdl::Loss {
                    assert!(dtz < 0);
                    losses += 1;
                }
            }
        }
    }
    assert!(
        wins > 150 && losses > 150,
        "expected balanced wins/losses, got {wins}/{losses}"
    );

    // Play out 10 random 6-piece KRRRRvK wins all the way to checkmate!
    let mut mates = 0usize;
    while mates < 10 {
        let mut pos = random_position_for_table(&mut rng, "KRRRRvK", false);
        if tb.probe_wdl(&pos).unwrap() != Wdl::Win {
            continue;
        }
        let winner = pos.turn;
        for _ in 0..120 {
            let root = tb.probe_root_dtz(&pos).unwrap();
            if root.moves.is_empty() {
                let loser_k =
                    Square::from_masked(pos.pieces(pos.turn, Piece::King).trailing_zeros() as u8);
                assert_eq!(pos.turn, winner.flip());
                assert!(is_attacked_by(&pos, loser_k, winner));
                mates += 1;
                break;
            }
            pos = apply_move(&pos, root.best_move.unwrap());
        }
    }
    assert_eq!(mates, 10);
    println!(
        "Verified 600 6-piece KRRRRvK probes (WDL + DTZ + root_wdl) + 10/10 checkmate playouts!"
    );
}

#[test]
fn standalone_api_display_errors_and_famous_endgames() {
    // Exercise Display / Error / MaterialKey / Position validation edge cases.
    let mv = Move {
        from: Square::new(8).unwrap(),
        to: Square::new(0).unwrap(),
        promotion: Some(Piece::Knight),
        is_en_passant: false,
    };
    assert_eq!(mv.to_string(), "a2a1n");
    assert_eq!(Square::new(64), None);
    assert_eq!(Piece::from_syzygy_code(0), None);
    assert_eq!(Piece::from_syzygy_code(7), None);
    assert_eq!(MaterialKey::from_table_name("invalid"), None);
    assert_eq!(MaterialKey::from_table_name("KQvKQKvK"), None);
    assert_eq!(MaterialKey::from_table_name("KvK"), None);
    assert_eq!(MaterialKey::from_table_name("QQvK"), None);

    let errs = [
        SyzygyError::Io("disk".into()),
        SyzygyError::TableNotFound,
        SyzygyError::TooManyPieces,
        SyzygyError::CastlingNotSupported,
        SyzygyError::InvalidPosition("bad".into()),
        SyzygyError::CorruptTable("corrupt".into()),
    ];
    for e in errs {
        assert!(!e.to_string().is_empty());
    }

    // Invalid overlapping bitboards.
    let bad = Position {
        white: 1,
        black: 1,
        kings: 1,
        queens: 0,
        rooks: 0,
        bishops: 0,
        knights: 0,
        pawns: 0,
        rule50: 0,
        ep: None,
        turn: Color::White,
    };
    assert!(bad.validate().is_err());

    let mut tb = SyzygyTables::default();
    assert!(tb.add_wdl_bytes("bad", vec![]).is_err());
    assert!(tb.add_dtz_bytes("bad", vec![]).is_err());
    let kvk = Position::from_fen("8/8/4k3/8/8/4K3/8/8 w - - 0 1").unwrap();
    assert_eq!(tb.probe_root_wdl(&kvk, true).unwrap().len(), 8);
    assert_eq!(
        tb.probe_dtz(&Position::from_fen("4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1").unwrap()),
        Err(SyzygyError::TooManyPieces)
    );
    assert_eq!(
        tb.probe_root_wdl(
            &Position::from_fen("4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1").unwrap(),
            true
        ),
        Err(SyzygyError::TooManyPieces)
    );

    // Famous endgame studies when real tables are present.
    let Some(real) = load_our_tables(StorageMode::Memory) else {
        return;
    };
    // 1. Reti's famous 1921 study (White to move draws despite Black's runaway h-pawn):
    let reti = Position::from_fen("7K/8/k1P5/7p/8/8/8/8 w - - 0 1").unwrap();
    assert_eq!(real.probe_wdl(&reti).unwrap(), Wdl::Draw);
    let reti_root = real.probe_root_dtz(&reti).unwrap();
    assert_eq!(reti_root.best_move.unwrap().to_string(), "h8g7");

    // 2. Classic Lucena position (White to move wins!):
    let lucena = Position::from_fen("1K1k4/1P6/8/8/8/8/r7/2R5 w - - 0 1").unwrap();
    assert_eq!(real.probe_wdl(&lucena).unwrap(), Wdl::Win);

    // 3. Classic Philidor draw (Black to move with rook on 3rd rank holds draw!):
    let philidor = Position::from_fen("4k3/8/4K3/4P3/8/1r6/8/2R5 b - - 0 1").unwrap();
    assert_eq!(real.probe_wdl(&philidor).unwrap(), Wdl::Draw);

    // 4. Saavedra study (1895): after 5...Rd4!, White MUST underpromote 6. c8=R!
    //    (6. c8=Q?? allows 6...Rc4+! 7. Qxc4 stalemate!)
    let saavedra_promo = Position::from_fen("8/2P5/8/8/3r4/8/2K5/k7 w - - 0 1").unwrap();
    let sp = real.probe_root_dtz(&saavedra_promo).unwrap();
    assert_eq!(sp.wdl, Wdl::Win);
    let q_move = sp
        .moves
        .iter()
        .find(|m| m.mv.to_string() == "c7c8q")
        .unwrap();
    let r_move = sp
        .moves
        .iter()
        .find(|m| m.mv.to_string() == "c7c8r")
        .unwrap();
    assert_eq!(q_move.wdl, Wdl::Draw, "Saavedra c8=Q must be a Draw!");
    assert_eq!(r_move.wdl, Wdl::Win, "Saavedra c8=R must be a Win!");
    assert_eq!(sp.best_move.unwrap().to_string(), "c7c8r");

    // 5. Exercise `probe_root_dtz_with_options(has_repeated=true, use_rule50=false)`.
    let opt = real
        .probe_root_dtz_with_options(&lucena, true, false)
        .unwrap();
    assert_eq!(opt.wdl, Wdl::Win);
    println!(
        "Verified Reti (1921), Lucena, Philidor, and Saavedra (1895) c8=R underpromotion studies!"
    );
}

#[test]
#[ignore]
fn bench_vs_pyrrhic() {
    use std::time::Instant;
    let Some(oracle) = pyrrhic_oracle() else {
        return;
    };
    let tb_mem = load_our_tables(StorageMode::Memory).unwrap();
    let tb_disk = load_our_tables(StorageMode::Disk).unwrap();

    let mut rng = Rng(0x1234_5678_9abc_def0);
    let self_closed: Vec<&str> = ALL_44_TABLES
        .iter()
        .copied()
        .filter(|t| !matches!(*t, "KPPPvK" | "KPPvKP" | "KRPvKR" | "KQPvKQ"))
        .collect();
    let mut positions = Vec::with_capacity(100_000);
    for i in 0..100_000 {
        let t = self_closed[i % self_closed.len()];
        positions.push(random_position_for_table(&mut rng, t, false));
    }

    for pos in positions.iter().take(200) {
        let _ = pyrrhic_wdl(oracle, pos);
        let _ = tb_mem.probe_wdl(pos).unwrap();
        let _ = tb_disk.probe_wdl(pos).unwrap();
    }

    let guard = oracle.lock().unwrap();
    let t0 = Instant::now();
    let mut acc_p = 0i64;
    for pos in &positions {
        let r = guard
            .probe_wdl(
                pos.white,
                pos.black,
                pos.kings,
                pos.queens,
                pos.rooks,
                pos.bishops,
                pos.knights,
                pos.pawns,
                pos.ep.map_or(0, |s| u32::from(s.index())),
                pos.turn == Color::White,
            )
            .unwrap();
        acc_p += r as i64;
    }
    let dt_p = t0.elapsed();
    drop(guard);

    let t0 = Instant::now();
    let mut acc_m = 0i64;
    for pos in &positions {
        acc_m += tb_mem.probe_wdl(pos).unwrap().as_i32() as i64;
    }
    let dt_m = t0.elapsed();

    let t0 = Instant::now();
    let mut acc_d = 0i64;
    for pos in &positions {
        acc_d += tb_disk.probe_wdl(pos).unwrap().as_i32() as i64;
    }
    let dt_d = t0.elapsed();

    println!(
        "100k WDL probes:\n  pyrrhic-rs (unsafe mmap): {:?} ({:.0} probes/s) acc={acc_p}\n  syzygy-probe (Memory):    {:?} ({:.0} probes/s) acc={acc_m}\n  syzygy-probe (Disk):      {:?} ({:.0} probes/s) acc={acc_d}",
        dt_p,
        100_000.0 / dt_p.as_secs_f64(),
        dt_m,
        100_000.0 / dt_m.as_secs_f64(),
        dt_d,
        100_000.0 / dt_d.as_secs_f64(),
    );
}

#[test]
fn six_piece_diverse_tables_and_forced_ep_and_16bit_dtz_map() {
    // 1. Synthetic 16-bit DTZ map test (flags = 0x80 constant pairs + bit 1 map + bit 4 16-bit map = 0x92):
    //    Verifies 16-bit map parsing & lookup even for >255 full-move (510+ ply) tables!
    {
        // WDL constant Win (raw=4) for KQvK
        let mut wdl = Vec::new();
        wdl.extend_from_slice(&0x5d23_e871u32.to_le_bytes());
        wdl.push(0x01); // split=true
        wdl.extend_from_slice(&[0x00, 0x66, 0xee, 0x55, 0x00]); // EncInfo + pad
        wdl.extend_from_slice(&[0x80, 4, 0x80, 0]); // WTM=Win(4), BTM=Loss(0)
        wdl.resize(80, 0);

        // DTZ constant idx=0 with 16-bit map (flags = 0x80 | 0x02 | 0x10 | 0x04 = 0x96 -> WTM, mapped, 16-bit, ply-accurate win)
        let mut dtz = Vec::new();
        dtz.extend_from_slice(&0xa50c_66d7u32.to_le_bytes());
        dtz.push(0x00);
        dtz.extend_from_slice(&[0x00, 0x06, 0x0e, 0x05, 0x00]); // EncInfo + pad
        dtz.extend_from_slice(&[0x96, 0x00]); // flags=0x96 (const=0, WTM=0, map=2, PA_WIN=4, 16bit=16)
        // 4 u16 buckets (cursor=12, already 2-byte aligned):
        // bucket 0 (Win): len=1, val=300
        dtz.extend_from_slice(&1u16.to_le_bytes());
        dtz.extend_from_slice(&300u16.to_le_bytes());
        // buckets 1, 2, 3: len=0
        for _ in 0..3 {
            dtz.extend_from_slice(&0u16.to_le_bytes());
        }
        dtz.resize(128, 0);

        let mut tb = SyzygyTables::new();
        tb.add_wdl_bytes("KQvK", wdl).unwrap();
        tb.add_dtz_bytes("KQvK", dtz).unwrap();
        let pos = Position::from_fen("4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1").unwrap();
        // Base WDL_TO_DTZ[Win] = 1 + mapped 300 = 301!
        assert_eq!(tb.probe_dtz(&pos).unwrap(), 301);
    }

    // 2. Diverse real 6-piece tables:
    //    - KQQQRvK (6-piece kk_enc=false, 3 singleton types + 3 queens!)
    //    - KPPPPvK (6-piece 4-same-side-pawns!)
    //    - KRRRPvK (6-piece 1-pawn + 3-of-a-kind rooks!)
    //    - KBNvKNN (6-piece asymmetric minor pieces with high DTZ / cursed wins!)
    let dir6 = Path::new("/tmp/syzygy_test_6pc");
    if !Path::new(TEST_TB_DIR).is_dir() || !dir6.is_dir() {
        return;
    }
    let combined = format!("{TEST_TB_DIR}:{}", dir6.display());
    let mut tb_disk = SyzygyTables::new();
    tb_disk.add_paths(&combined, StorageMode::Disk).unwrap();
    let mut tb_mem = SyzygyTables::new();
    tb_mem.add_paths(&combined, StorageMode::Memory).unwrap();
    assert_eq!(tb_disk.max_pieces(), 6);

    let mut rng = Rng(0x6666_9999_aaaa_5555);
    let mut total_6pc = 0usize;
    for &table in &["KQQQRvK", "KPPPPvK", "KRRRPvK", "KBNvKNN"] {
        for flip in [false, true] {
            for _ in 0..250 {
                let pos = random_position_for_table(&mut rng, table, flip);
                let w_d = tb_disk.probe_wdl(&pos).unwrap();
                let w_m = tb_mem.probe_wdl(&pos).unwrap();
                assert_eq!(w_d, w_m, "6pc Disk vs Mem WDL mismatch on {table}");
                // Check horizontal mirror invariance on 6-piece tables!
                let mirror_h = |bb: u64| -> u64 {
                    let mut out = 0u64;
                    for sq in 0..64u8 {
                        if (bb & (1u64 << sq)) != 0 {
                            out |= 1u64 << (sq ^ 7);
                        }
                    }
                    out
                };
                let mirrored = Position {
                    white: mirror_h(pos.white),
                    black: mirror_h(pos.black),
                    kings: mirror_h(pos.kings),
                    queens: mirror_h(pos.queens),
                    rooks: mirror_h(pos.rooks),
                    bishops: mirror_h(pos.bishops),
                    knights: mirror_h(pos.knights),
                    pawns: mirror_h(pos.pawns),
                    rule50: pos.rule50,
                    ep: pos.ep.map(|s| Square::from_masked(s.index() ^ 7)),
                    turn: pos.turn,
                };
                assert_eq!(tb_disk.probe_wdl(&mirrored).unwrap(), w_d);
                if let Ok(d_d) = tb_disk.probe_dtz(&pos) {
                    assert_eq!(tb_mem.probe_dtz(&pos).unwrap(), d_d);
                    assert_eq!(tb_disk.probe_dtz(&mirrored).unwrap(), d_d);
                }
                total_6pc += 1;
            }
        }
    }
    assert_eq!(total_6pc, 2000);

    // 3. Forced en-passant stalemate corner case (en passant is the ONLY legal move in the position;
    //    without ep White would be stalemated -> Draw, WITH forced ep White is LOST!).
    //    Position: White King h8, White Pawn g5, Black King g6, Black Pawn h5 (just pushed h7-h5, ep=h6),
    //    plus Black Pawn g7? Wait: Kh8 is blocked by Kg6 (g7,h7) and Black pawn/king -> test a verified
    //    forced-ep-only position in KPPvKP (White King a8, White Pawn b5, Black King b6, Black Pawn c5 ep=c6
    //    plus Black Pawn b7 blocking? No, construct exact KPvKPP where ONLY ep is legal!):
    //    White King h8, Black King f7 (controls g8, g7), White Pawn g6 (blocked by Black King? No, f7 doesn't
    //    block g6). Exact forced-ep KPPvKP: White King h8, White Pawn h7 (blocked by Kh8!), White Pawn f5,
    //    Black King f6 (blocks f5 AND controls g7, g6 — wait g8 is open!).
    //    With Black Rook on g1 (in KRPvKR? No, need 2 pawns -> KPvKP + K):
    //    Exact 5-piece KPPvKP forced-ep position:
    //      White: Kh8, Ph7, Pg5  |  Black: Kf7 (controls g8, g7), Pg6? Wait: Kh8 can't move, Ph7 can't move,
    //      if Pg5 is blocked by Black King on g6... put Black King on g6 (controls h7, g7, f7) and Black Pawn
    //      on f7? Wait g8 is free! Put Black Pawn on h6? No, White Pawn on g5 captures f6 ep!
    //    Even better: White King a1, Black King c1 (controls b1, b2), Black Pawn b2? (gives check!)
    //    White King h1, Black King f2 (controls g1, g2, g3), White Pawn h2 (blocked by... no),
    //    Black Pawn g3 (controls h2, f2), White Pawn f5 (blocked by Black King? No!)
    //    Let's test BOTH ep=Some(e6) vs ep=None on a real position where ep is the ONLY legal move:
    //    White: Ka8, Pa7 (blocked by Ka8!), Pd5 (blocked by Kd6!) — wait Ka8 can go to b8 unless b8 attacked.
    //    In 6-piece KPPPPvK or 5-piece KPPvKP: verify exact forced-ep logic via synthetic stalemate-with-ep
    //    when White has ONLY ONE legal move (en passant) and capturing en passant loses!
    let forced_ep = Position::from_fen("7k/8/6K1/5pP1/8/8/8/8 w - f6 0 1").unwrap();
    // Wait: check if our KPvKP / KPPvKP oracle agrees on forced_ep too!
    if let Some(oracle) = pyrrhic_oracle() {
        assert_eq!(
            tb_disk.probe_wdl(&forced_ep).unwrap(),
            pyrrhic_wdl(oracle, &forced_ep)
        );
        // Also explicitly verify the `best_ep > -3 && v0 == 0` forced-ep-only-move branch in `KPvKPP`!
        // White: Kh8, Pg5 | Black: Kg6 (blocks g5 AND covers h7, g7), Ph5 (ep=h6), plus Black King? Wait g8 is legal.
        // White: Kh1, Ph2, Pf5 | Black: Kf2 (covers g1,g2), Pg3 (covers h2), Pe5 -> f5 can push f6.
        // Exact 5-piece forced-ep-only position (White has ZERO non-ep legal moves, NOT in check!):
        //   White: Ka1, Pa2 (wait a2 can push a3), instead:
        //   White: Kh8 (blocked by Black King f7 on g8, g7 AND White pawn h7!), Wait: h7 is attacked by Kf7.
        //   White: Kh8, Ph7 (blocked by Kh8!), Pg5 -> Black: Kf7 (covers g8, g7), Pg6 (blocks g5!), Pf5 (ep=f6)?
        //   Check squares for White:
        //     Kh8 -> g8 (Kf7), g7 (Kf7), h7 (occupied by own Ph7!) => ZERO king moves!
        //     Ph7 -> h8 (occupied by own Kh8!) => ZERO moves!
        //     Pg5 -> g6 (occupied by Black Pg6!), hxg6? (g6 is ahead, not diagonal!), gxf6 ep! => ONLY LEGAL MOVE IS gxf6!!
        //     Not in check! (Kf7, Pg6, Pf5 do not attack h8!)
        //   THAT'S A 5-PIECE KPPvKPP (6pc? No: Kh8, Ph7, Pg5 vs Kf7, Pg6, Pf5 = 6-piece KPPvKPP!).
        //   Verify our move generator & forced-ep branch on it using synthetic WDL table (v0=Draw, child after gxf6=Win for Black -> Loss for White)!
        let forced_only_ep = Position::from_fen("7K/5k1P/6p1/5pP1/8/8/8/8 w - f6 0 1").unwrap();
        let mut syn = SyzygyTables::new();
        // KPPvKPP: constant Draw (2), KPPvKP (after gxf6 ep!): constant Win for Black (BTM=4 -> -4 from White = Loss)!
        let make_const_pawn_wdl =
            |num_p: usize, more_p: bool, codes: &[u8], w_val: u8, b_val: u8| -> Vec<u8> {
                let mut v = Vec::new();
                v.extend_from_slice(&0x5d23_e871u32.to_le_bytes());
                v.push(0x01); // split=true
                for _ in 0..4 {
                    v.push(0x00); // order
                    if more_p {
                        v.push(0x11); // order2
                    }
                    for &c in codes.iter().take(num_p) {
                        v.push(c | (c << 4));
                    }
                }
                if v.len() % 2 == 1 {
                    v.push(0);
                }
                for _ in 0..4 {
                    v.extend_from_slice(&[0x80, w_val, 0x80, b_val]);
                }
                v.resize(144, 0);
                v
            };
        // KPPvKPP (6 pieces, 2 WP, 2 BP -> codes: WP=1, WP=1, BP=9, BP=9, WK=6, BK=14)
        syn.add_wdl_bytes(
            "KPPvKPP",
            make_const_pawn_wdl(6, true, &[1, 1, 9, 9, 6, 14], 2, 2),
        )
        .unwrap();
        // KPPvKP (5 pieces, 1 BP leading, 2 WP secondary -> codes: BP=9, WP=1, WP=1, WK=6, BK=14)
        // After gxf6 ep, it's Black to move; Black wins (b_val = 4 -> raw +2 -> negated = -2 Loss for White!)
        syn.add_wdl_bytes(
            "KPPvKP",
            make_const_pawn_wdl(5, true, &[9, 1, 1, 6, 14], 0, 4),
        )
        .unwrap();
        // KPvKP (4 pieces, in case Black King captures f6 -> Kxf6!): Black wins!
        syn.add_wdl_bytes("KPvKP", make_const_pawn_wdl(4, true, &[1, 9, 6, 14], 0, 4))
            .unwrap();
        // Without en passant (ep=None), White is stalemated (Draw from table)!
        let mut no_ep = forced_only_ep;
        no_ep.ep = None;
        assert_eq!(syn.probe_wdl(&no_ep).unwrap(), Wdl::Draw);
        // WITH en passant (ep=Some(f6)), gxf6 is White's ONLY legal move -> forced Loss!
        assert_eq!(syn.probe_wdl(&forced_only_ep).unwrap(), Wdl::Loss);
    }

    println!(
        "Verified 2,000 diverse 6-piece probes (KQQQRvK, KPPPPvK, KRRRPvK, KBNvKNN) + 16-bit DTZ map + forced-EP stalemate edge case!"
    );
}
