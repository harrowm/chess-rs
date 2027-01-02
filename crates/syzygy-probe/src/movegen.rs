//! Compact, zero-dependency, 100% safe-Rust endgame move generation and legality checking.

use crate::types::{BoardAdapter, Color, Move, Piece, Position, Square};

/// Returns the least-significant set square and clears it from `bb`.
#[inline]
pub(crate) fn pop_lsb(bb: &mut u64) -> Square {
    let sq = bb.trailing_zeros() as u8;
    *bb &= *bb - 1;
    Square::from_masked(sq)
}

/// True if `sq` is attacked by any piece of color `by` in `pos`.
#[inline]
pub(crate) fn is_attacked_by<A: BoardAdapter>(pos: &Position, sq: Square, by: Color) -> bool {
    let occ = pos.occupied();
    let them = pos.by_color(by);

    // A pawn of color `by` attacks `sq` iff a pawn of color `by.flip()` on `sq` attacks that pawn.
    if (A::pawn_attacks(by.flip(), sq) & them & pos.pawns) != 0 {
        return true;
    }
    if (A::knight_attacks(sq) & them & pos.knights) != 0 {
        return true;
    }
    if (A::king_attacks(sq) & them & pos.kings) != 0 {
        return true;
    }
    let diag = them & (pos.bishops | pos.queens);
    if diag != 0 && (A::bishop_attacks(sq, occ) & diag) != 0 {
        return true;
    }
    let ortho = them & (pos.rooks | pos.queens);
    ortho != 0 && (A::rook_attacks(sq, occ) & ortho) != 0
}

/// True if the side to move is currently in check.
#[inline]
pub(crate) fn is_in_check<A: BoardAdapter>(pos: &Position) -> bool {
    let kbb = pos.pieces(pos.turn, Piece::King);
    if kbb == 0 {
        return false;
    }
    let ksq = Square::from_masked(kbb.trailing_zeros() as u8);
    is_attacked_by::<A>(pos, ksq, pos.turn.flip())
}

/// True if `mv` is a capture (including en passant) in `pos`.
#[inline]
pub(crate) fn is_capture(pos: &Position, mv: Move) -> bool {
    mv.is_en_passant || (pos.by_color(pos.turn.flip()) & mv.to.bit()) != 0
}

/// True if `mv` moves a pawn in `pos`.
#[inline]
pub(crate) fn is_pawn_move(pos: &Position, mv: Move) -> bool {
    (pos.pawns & mv.from.bit()) != 0
}

/// Applies `mv` to `pos`, returning `Some(next_pos)` if the move leaves the mover's king safe.
pub(crate) fn do_move<A: BoardAdapter>(pos: &Position, mv: Move) -> Option<Position> {
    let us = pos.turn;
    let them = us.flip();
    let from_bit = mv.from.bit();
    let to_bit = mv.to.bit();
    let from_to = from_bit | to_bit;

    let mut next = *pos;
    let moving_pawn = (pos.pawns & from_bit) != 0;
    let cap_normal = (pos.by_color(them) & to_bit) != 0;

    // Remove captured piece (normal or en passant).
    if mv.is_en_passant {
        let cap_sq = Square::from_masked(mv.to.index() ^ 8);
        let cap_bit = cap_sq.bit();
        match them {
            Color::White => next.white &= !cap_bit,
            Color::Black => next.black &= !cap_bit,
        }
        next.pawns &= !cap_bit;
    } else if cap_normal {
        match them {
            Color::White => next.white &= !to_bit,
            Color::Black => next.black &= !to_bit,
        }
        next.queens &= !to_bit;
        next.rooks &= !to_bit;
        next.bishops &= !to_bit;
        next.knights &= !to_bit;
        next.pawns &= !to_bit;
    }

    // Move our piece on color bitboard.
    match us {
        Color::White => next.white ^= from_to,
        Color::Black => next.black ^= from_to,
    }

    // Move our piece on piece-type bitboard (handling promotions).
    if moving_pawn {
        next.pawns &= !from_bit;
        match mv.promotion {
            Some(Piece::Queen) => next.queens |= to_bit,
            Some(Piece::Rook) => next.rooks |= to_bit,
            Some(Piece::Bishop) => next.bishops |= to_bit,
            Some(Piece::Knight) => next.knights |= to_bit,
            _ => next.pawns |= to_bit,
        }
    } else if (pos.kings & from_bit) != 0 {
        next.kings ^= from_to;
    } else if (pos.queens & from_bit) != 0 {
        next.queens ^= from_to;
    } else if (pos.rooks & from_bit) != 0 {
        next.rooks ^= from_to;
    } else if (pos.bishops & from_bit) != 0 {
        next.bishops ^= from_to;
    } else if (pos.knights & from_bit) != 0 {
        next.knights ^= from_to;
    } else {
        return None;
    }

    // Check legality: our own king must not be attacked by `them`.
    let our_kbb = next.pieces(us, Piece::King);
    if our_kbb == 0 {
        return None;
    }
    let our_ksq = Square::from_masked(our_kbb.trailing_zeros() as u8);
    if is_attacked_by::<A>(&next, our_ksq, them) {
        return None;
    }

    // Update halfmove clock, en passant target, and side to move.
    next.rule50 = if moving_pawn || cap_normal || mv.is_en_passant {
        0
    } else {
        pos.rule50.saturating_add(1)
    };

    next.ep = None;
    if moving_pawn && mv.from.index().abs_diff(mv.to.index()) == 16 {
        let ep_sq = Square::from_masked((mv.from.index() + mv.to.index()) / 2);
        if (A::pawn_attacks(us, ep_sq) & next.pieces(them, Piece::Pawn)) != 0 {
            next.ep = Some(ep_sq);
        }
    }

    next.turn = them;
    Some(next)
}

const PROMOS: [Piece; 4] = [Piece::Queen, Piece::Rook, Piece::Bishop, Piece::Knight];

/// Pushes pseudo-legal moves (including all 4 promotion choices on rank 1/8).
#[inline]
fn push_pawn_moves(out: &mut Vec<Move>, from: Square, to: Square, is_ep: bool) {
    let r = to.rank();
    if r == 0 || r == 7 {
        for p in PROMOS {
            out.push(Move {
                from,
                to,
                promotion: Some(p),
                is_en_passant: false,
            });
        }
    } else {
        out.push(Move {
            from,
            to,
            promotion: None,
            is_en_passant: is_ep,
        });
    }
}

/// Fixed-capacity stack buffer for capture generation (zero heap allocations during WDL probing).
pub(crate) struct CaptureBuf {
    moves: [Move; 64],
    len: usize,
}

impl CaptureBuf {
    #[inline]
    pub(crate) const fn new() -> Self {
        const EMPTY: Move = Move {
            from: Square::from_masked(0),
            to: Square::from_masked(0),
            promotion: None,
            is_en_passant: false,
        };
        Self {
            moves: [EMPTY; 64],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, mv: Move) {
        if self.len < self.moves.len() {
            self.moves[self.len] = mv;
            self.len += 1;
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

/// Pushes pseudo-legal captures into a stack buffer (including all 4 promotion choices on rank 1/8).
#[inline]
fn push_pawn_caps(out: &mut CaptureBuf, from: Square, to: Square, is_ep: bool) {
    let r = to.rank();
    if r == 0 || r == 7 {
        for p in PROMOS {
            out.push(Move {
                from,
                to,
                promotion: Some(p),
                is_en_passant: false,
            });
        }
    } else {
        out.push(Move {
            from,
            to,
            promotion: None,
            is_en_passant: is_ep,
        });
    }
}

/// Generates all pseudo-legal captures into a zero-allocation stack buffer.
pub(crate) fn gen_captures<A: BoardAdapter>(pos: &Position, out: &mut CaptureBuf) {
    let us = pos.turn;
    let them = us.flip();
    let occ = pos.occupied();
    let enemy = pos.by_color(them) & !pos.kings;

    // Pawn captures + en passant.
    let mut pawns = pos.pieces(us, Piece::Pawn);
    while pawns != 0 {
        let from = pop_lsb(&mut pawns);
        let mut targets = A::pawn_attacks(us, from) & enemy;
        while targets != 0 {
            let to = pop_lsb(&mut targets);
            push_pawn_caps(out, from, to, false);
        }
        if let Some(ep_sq) = pos.ep
            && (A::pawn_attacks(us, from) & ep_sq.bit()) != 0
        {
            out.push(Move {
                from,
                to: ep_sq,
                promotion: None,
                is_en_passant: true,
            });
        }
    }

    // Non-pawn captures.
    let mut knights = pos.pieces(us, Piece::Knight);
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut att = A::knight_attacks(from) & enemy;
        while att != 0 {
            out.push(Move {
                from,
                to: pop_lsb(&mut att),
                promotion: None,
                is_en_passant: false,
            });
        }
    }
    let mut bishops = pos.pieces(us, Piece::Bishop);
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut att = A::bishop_attacks(from, occ) & enemy;
        while att != 0 {
            out.push(Move {
                from,
                to: pop_lsb(&mut att),
                promotion: None,
                is_en_passant: false,
            });
        }
    }
    let mut rooks = pos.pieces(us, Piece::Rook);
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut att = A::rook_attacks(from, occ) & enemy;
        while att != 0 {
            out.push(Move {
                from,
                to: pop_lsb(&mut att),
                promotion: None,
                is_en_passant: false,
            });
        }
    }
    let mut queens = pos.pieces(us, Piece::Queen);
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut att = A::queen_attacks(from, occ) & enemy;
        while att != 0 {
            out.push(Move {
                from,
                to: pop_lsb(&mut att),
                promotion: None,
                is_en_passant: false,
            });
        }
    }
    let mut kings = pos.pieces(us, Piece::King);
    while kings != 0 {
        let from = pop_lsb(&mut kings);
        let mut att = A::king_attacks(from) & enemy;
        while att != 0 {
            out.push(Move {
                from,
                to: pop_lsb(&mut att),
                promotion: None,
                is_en_passant: false,
            });
        }
    }
}

/// Generates all pseudo-legal moves (captures + quiets + promotions).
pub(crate) fn gen_pseudo_legal<A: BoardAdapter>(pos: &Position, out: &mut Vec<Move>) {
    let us = pos.turn;
    let occ = pos.occupied();
    let empty = !occ;
    let not_us = !pos.by_color(us) & !pos.kings;

    // Pawn captures & pushes.
    let enemy = pos.by_color(us.flip()) & !pos.kings;
    let mut pawns = pos.pieces(us, Piece::Pawn);
    while pawns != 0 {
        let from = pop_lsb(&mut pawns);
        let mut caps = A::pawn_attacks(us, from) & enemy;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            push_pawn_moves(out, from, to, false);
        }
        if let Some(ep_sq) = pos.ep
            && (A::pawn_attacks(us, from) & ep_sq.bit()) != 0
        {
            out.push(Move {
                from,
                to: ep_sq,
                promotion: None,
                is_en_passant: true,
            });
        }
        match us {
            Color::White => {
                let step1 = from.index() + 8;
                if step1 < 64 && (empty & (1u64 << step1)) != 0 {
                    push_pawn_moves(out, from, Square::from_masked(step1), false);
                    if from.rank() == 1 {
                        let step2 = from.index() + 16;
                        if (empty & (1u64 << step2)) != 0 {
                            out.push(Move {
                                from,
                                to: Square::from_masked(step2),
                                promotion: None,
                                is_en_passant: false,
                            });
                        }
                    }
                }
            }
            Color::Black => {
                if let Some(step1) = from.index().checked_sub(8)
                    && (empty & (1u64 << step1)) != 0
                {
                    push_pawn_moves(out, from, Square::from_masked(step1), false);
                    if from.rank() == 6 {
                        let step2 = from.index() - 16;
                        if (empty & (1u64 << step2)) != 0 {
                            out.push(Move {
                                from,
                                to: Square::from_masked(step2),
                                promotion: None,
                                is_en_passant: false,
                            });
                        }
                    }
                }
            }
        }
    }

    gen_piece_moves::<A>(pos, not_us, occ, out);
}

#[inline]
fn gen_piece_moves<A: BoardAdapter>(
    pos: &Position,
    target_mask: u64,
    occ: u64,
    out: &mut Vec<Move>,
) {
    let us = pos.turn;

    let mut knights = pos.pieces(us, Piece::Knight);
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut att = A::knight_attacks(from) & target_mask;
        while att != 0 {
            out.push(Move {
                from,
                to: pop_lsb(&mut att),
                promotion: None,
                is_en_passant: false,
            });
        }
    }

    let mut bishops = pos.pieces(us, Piece::Bishop);
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut att = A::bishop_attacks(from, occ) & target_mask;
        while att != 0 {
            out.push(Move {
                from,
                to: pop_lsb(&mut att),
                promotion: None,
                is_en_passant: false,
            });
        }
    }

    let mut rooks = pos.pieces(us, Piece::Rook);
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut att = A::rook_attacks(from, occ) & target_mask;
        while att != 0 {
            out.push(Move {
                from,
                to: pop_lsb(&mut att),
                promotion: None,
                is_en_passant: false,
            });
        }
    }

    let mut queens = pos.pieces(us, Piece::Queen);
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut att = A::queen_attacks(from, occ) & target_mask;
        while att != 0 {
            out.push(Move {
                from,
                to: pop_lsb(&mut att),
                promotion: None,
                is_en_passant: false,
            });
        }
    }

    let mut kings = pos.pieces(us, Piece::King);
    while kings != 0 {
        let from = pop_lsb(&mut kings);
        let mut att = A::king_attacks(from) & target_mask;
        while att != 0 {
            out.push(Move {
                from,
                to: pop_lsb(&mut att),
                promotion: None,
                is_en_passant: false,
            });
        }
    }
}

/// Generates all legal moves in `pos`.
pub(crate) fn gen_legal<A: BoardAdapter>(pos: &Position) -> Vec<Move> {
    let mut pseudo = Vec::with_capacity(64);
    gen_pseudo_legal::<A>(pos, &mut pseudo);
    pseudo
        .into_iter()
        .filter(|&mv| do_move::<A>(pos, mv).is_some())
        .collect()
}

/// True if `pos` is checkmate (side to move is in check and has no legal moves).
pub(crate) fn is_checkmate<A: BoardAdapter>(pos: &Position) -> bool {
    if !is_in_check::<A>(pos) {
        return false;
    }
    let mut pseudo = Vec::with_capacity(32);
    gen_pseudo_legal::<A>(pos, &mut pseudo);
    !pseudo.iter().any(|&mv| do_move::<A>(pos, mv).is_some())
}
