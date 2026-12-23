//! Criterion microbenchmarks for Perft and legal move generation.

use chess_rs::board::Position;
use chess_rs::board::moves::MoveList;
use criterion::{Criterion, criterion_group, criterion_main};

fn bench_movegen(c: &mut Criterion) {
    let kiwipete =
        Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
            .expect("valid Kiwipete FEN");
    let mut list = MoveList::new();

    c.bench_function("movegen_kiwipete", |b| {
        b.iter(|| {
            kiwipete.generate_legal(&mut list);
            std::hint::black_box(list.len())
        });
    });

    c.bench_function("perft_startpos_d4", |b| {
        let mut pos = Position::startpos();
        b.iter(|| std::hint::black_box(pos.perft(4)));
    });
}

criterion_group!(benches, bench_movegen);
criterion_main!(benches);
