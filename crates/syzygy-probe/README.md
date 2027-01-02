# `syzygy-probe`

A **zero-`unsafe` (`#![forbid(unsafe_code)]`), zero-dependency, clean-room pure Rust** prober for 3–7 piece Syzygy chess endgame tablebases (`.rtbw` WDL and `.rtbz` DTZ).

## Why `syzygy-probe`?

- **100% Safe Rust (`#![forbid(unsafe_code)]`)**: No `libc`, no `malloc`/`free`, no `static mut`, no `mmap` UB, and no C or `c2rust` bindings.
- **Zero Runtime Dependencies**: Uses only the Rust standard library (`std`).
- **Dual-Licensed (`MIT OR Apache-2.0`)**: Compatible with both open-source and commercial chess engines.
- **Lock-Free Lazy SMP Ready**: `SyzygyTables` is `Send + Sync` with zero global mutable state. Share an `Arc<SyzygyTables>` across any number of search threads; disk mode uses safe positioned file I/O (`FileExt::read_at` / `seek_read`) with zero lock contention.
- **Defensive Parsing**: All headers, Huffman lengths, Re-Pair grammar edges (including cycle detection), sparse indices, and block bounds are validated, returning `Err(SyzygyError::CorruptTable(_))` rather than panicking or crashing on malformed files.
- **Batteries Included or Custom Adapter**: Works out of the box with `BuiltInAdapter`, or plug in your own engine's attack tables via `BoardAdapter`.

## Quick Start

```rust,no_run
use syzygy_probe::{Position, StorageMode, SyzygyTables};

fn main() -> Result<(), syzygy_probe::SyzygyError> {
    let mut tb = SyzygyTables::new();
    tb.add_directory("/path/to/syzygy", StorageMode::Disk)?;

    let pos = Position::from_fen("8/8/8/4k3/8/8/4Q3/4K3 w - - 0 1")?;
    let wdl = tb.probe_wdl(&pos)?;
    let root = tb.probe_root_dtz(&pos)?;
    println!("WDL={wdl:?}, DTZ={}, best={:?}", root.dtz, root.best_move);
    Ok(())
}
```
