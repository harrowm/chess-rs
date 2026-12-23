# chess-rs: engineering notes

Highly efficient, clean-room UCI chess engine in pure Rust. Licence `MIT OR Apache-2.0`.
Architecture and milestone roadmap live in `plan.md`; numbered architectural decisions live in
`docs/decisions.md`.

## Layering
`bin (src/bin/chess-rs.rs)` -> `uci` -> `engine` -> `search` -> `eval` -> `board`.
Lower layers never import upper layers. Core modules have no direct stdio/filesystem I/O so every
component is deterministically unit-tested. Core library uses `#![forbid(unsafe_code)]`.

## Commands
```sh
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test --no-fail-fast
cargo llvm-cov --no-report --no-fail-fast && ./scripts/check_coverage.sh
./scripts/check_coverage.sh --raise
cargo mutants -f src/board/movegen.rs -j 2
```

External test data (large EPD suites, opening books, tablebases) lives in `testdata/` (git-ignored).
Tests needing it print `SKIPPED`; `REQUIRE_TEST_DATA=1` makes them fail.

## Working agreements
- Document non-trivial design decisions in `docs/decisions.md` (D1, D2, ...).
- Module doc comment on every source file explaining what it models. Readability over cleverness.
- Never pipe a gate command through `tail`: it hides the exit status.
- Coverage floors in `coverage-floors.txt` only go up unless code is deliberately removed (explain
  why in the commit message).
- Mutation testing: new code gets tests; a mutant is excluded in `.cargo/mutants.toml` only when
  provably equivalent, with exact file:line:col and reason.
