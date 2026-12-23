//! Full tapered Hand-Crafted Evaluation (`HceEvaluator`).
//!
//! Extends the PeSTO material + piece-square baseline with pawn structure (cached in
//! `PawnTable`), safe piece mobility, king safety (pawn shield + king-ring attacker pressure),
//! bishop pair, open/semi-open file rooks, rooks on the 7th rank, knight outposts, passed pawn
//! king proximity, and opposite-colored bishop endgame scaling.

use std::sync::LazyLock;

use crate::board::Position;
use crate::board::attacks::{
    bishop_attacks, king_attacks, knight_attacks, queen_attacks, rook_attacks,
};
use crate::board::bitboard::Bitboard;
use crate::board::types::{Color, Piece, Square};
use crate::eval::pawn_table::PawnTable;
use crate::eval::pesto::PestoEvaluator;
use crate::eval::{Evaluator, MAX_PHASE, Score, game_phase};

const LIGHT_SQUARES: Bitboard = Bitboard(0x55AA_55AA_55AA_55AA);

/// Precomputed bitboard masks for pawn structure (adjacent files, passed-pawn front/rear spans).
struct PawnMasks {
    adjacent_files: [Bitboard; 8],
    passed_span: [[Bitboard; 64]; 2],
    outpost_span: [[Bitboard; 64]; 2],
    rear_file_span: [[Bitboard; 64]; 2],
}

static PAWN_MASKS: LazyLock<PawnMasks> = LazyLock::new(|| {
    let mut adjacent_files = [Bitboard::EMPTY; 8];
    for (f, mask) in adjacent_files.iter_mut().enumerate() {
        if f > 0 {
            *mask |= Bitboard::FILES[f - 1];
        }
        if f < 7 {
            *mask |= Bitboard::FILES[f + 1];
        }
    }

    let mut passed_span = [[Bitboard::EMPTY; 64]; 2];
    let mut outpost_span = [[Bitboard::EMPTY; 64]; 2];
    let mut rear_file_span = [[Bitboard::EMPTY; 64]; 2];
    for idx in 0..64u8 {
        let sq = Square::new(idx);
        let f = sq.file() as usize;
        let r = sq.rank() as usize;
        let three_files = Bitboard::FILES[f] | adjacent_files[f];

        let mut ahead_w = Bitboard::EMPTY;
        for rr in (r + 1)..8 {
            ahead_w |= Bitboard::RANKS[rr];
        }
        passed_span[Color::White.index()][sq.index()] = ahead_w & three_files;
        outpost_span[Color::White.index()][sq.index()] = ahead_w & adjacent_files[f];

        let mut ahead_b = Bitboard::EMPTY;
        for rr in 0..r {
            ahead_b |= Bitboard::RANKS[rr];
        }
        passed_span[Color::Black.index()][sq.index()] = ahead_b & three_files;
        outpost_span[Color::Black.index()][sq.index()] = ahead_b & adjacent_files[f];

        // Squares strictly behind `sq` on the same file (for Tarrasch's rook-behind-passer rule).
        rear_file_span[Color::White.index()][sq.index()] = ahead_b & Bitboard::FILES[f];
        rear_file_span[Color::Black.index()][sq.index()] = ahead_w & Bitboard::FILES[f];
    }

    PawnMasks {
        adjacent_files,
        passed_span,
        outpost_span,
        rear_file_span,
    }
});

/// Tunable evaluation weights (compatible with `eval::texel` coordinate descent).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HceWeights {
    pub doubled_pawn: Score,
    pub isolated_pawn: Score,
    pub connected_pawn: Score,
    pub passed_pawn: [Score; 8],
    pub passer_unblocked_eg: i16,
    pub passer_connected: Score,
    pub rook_behind_passer: Score,
    pub enemy_rook_behind_passer: Score,
    pub knight_mobility: Score,
    pub bishop_mobility: Score,
    pub rook_mobility: Score,
    pub queen_mobility: Score,
    pub bishop_pair: Score,
    pub rook_open_file: Score,
    pub rook_semi_open_file: Score,
    pub rook_on_seventh: Score,
    pub knight_outpost: Score,
    pub king_shield_close: i16,
    pub king_shield_far: i16,
    pub king_open_file_penalty: i16,
    pub tempo: i32,
}

impl Default for HceWeights {
    fn default() -> Self {
        Self {
            doubled_pawn: Score::new(-12, -22),
            isolated_pawn: Score::new(-14, -18),
            connected_pawn: Score::new(10, 12),
            passed_pawn: [
                Score::ZERO,
                Score::new(5, 10),
                Score::new(10, 18),
                Score::new(20, 35),
                Score::new(40, 65),
                Score::new(72, 115),
                Score::new(120, 185),
                Score::ZERO,
            ],
            passer_unblocked_eg: 12,
            passer_connected: Score::new(8, 18),
            rook_behind_passer: Score::new(10, 26),
            enemy_rook_behind_passer: Score::new(-8, -22),
            knight_mobility: Score::new(4, 4),
            bishop_mobility: Score::new(5, 5),
            rook_mobility: Score::new(3, 4),
            queen_mobility: Score::new(2, 3),
            bishop_pair: Score::new(30, 48),
            rook_open_file: Score::new(22, 12),
            rook_semi_open_file: Score::new(10, 6),
            rook_on_seventh: Score::new(18, 28),
            knight_outpost: Score::new(24, 16),
            king_shield_close: 12,
            king_shield_far: 6,
            king_open_file_penalty: -16,
            tempo: 12,
        }
    }
}

impl HceWeights {
    /// Flattens all tunable scalar weights into a vector for Texel tuning.
    #[must_use]
    pub fn to_vec(&self) -> Vec<i32> {
        let mut v = Vec::with_capacity(48);
        let push_score = |v: &mut Vec<i32>, s: Score| {
            v.push(i32::from(s.mg()));
            v.push(i32::from(s.eg()));
        };
        push_score(&mut v, self.doubled_pawn);
        push_score(&mut v, self.isolated_pawn);
        push_score(&mut v, self.connected_pawn);
        for &p in &self.passed_pawn[1..=6] {
            push_score(&mut v, p);
        }
        push_score(&mut v, self.passer_connected);
        push_score(&mut v, self.rook_behind_passer);
        push_score(&mut v, self.enemy_rook_behind_passer);
        push_score(&mut v, self.knight_mobility);
        push_score(&mut v, self.bishop_mobility);
        push_score(&mut v, self.rook_mobility);
        push_score(&mut v, self.queen_mobility);
        push_score(&mut v, self.bishop_pair);
        push_score(&mut v, self.rook_open_file);
        push_score(&mut v, self.rook_semi_open_file);
        push_score(&mut v, self.rook_on_seventh);
        push_score(&mut v, self.knight_outpost);
        v.push(i32::from(self.passer_unblocked_eg));
        v.push(i32::from(self.king_shield_close));
        v.push(i32::from(self.king_shield_far));
        v.push(i32::from(self.king_open_file_penalty));
        v.push(self.tempo);
        v
    }

    /// Reconstructs `HceWeights` from a flat Texel-tuned vector.
    #[must_use]
    pub fn from_vec(v: &[i32]) -> Self {
        let mut idx = 0usize;
        let mut next_score = || {
            let mg = v[idx].clamp(-2000, 2000) as i16;
            let eg = v[idx + 1].clamp(-2000, 2000) as i16;
            idx += 2;
            Score::new(mg, eg)
        };
        let doubled_pawn = next_score();
        let isolated_pawn = next_score();
        let connected_pawn = next_score();
        let mut passed_pawn = [Score::ZERO; 8];
        for slot in &mut passed_pawn[1..=6] {
            *slot = next_score();
        }
        let passer_connected = next_score();
        let rook_behind_passer = next_score();
        let enemy_rook_behind_passer = next_score();
        let knight_mobility = next_score();
        let bishop_mobility = next_score();
        let rook_mobility = next_score();
        let queen_mobility = next_score();
        let bishop_pair = next_score();
        let rook_open_file = next_score();
        let rook_semi_open_file = next_score();
        let rook_on_seventh = next_score();
        let knight_outpost = next_score();
        let passer_unblocked_eg = v[idx].clamp(-100, 100) as i16;
        let king_shield_close = v[idx + 1].clamp(-200, 200) as i16;
        let king_shield_far = v[idx + 2].clamp(-200, 200) as i16;
        let king_open_file_penalty = v[idx + 3].clamp(-200, 200) as i16;
        let tempo = v[idx + 4].clamp(-100, 100);
        Self {
            doubled_pawn,
            isolated_pawn,
            connected_pawn,
            passed_pawn,
            passer_unblocked_eg,
            passer_connected,
            rook_behind_passer,
            enemy_rook_behind_passer,
            knight_mobility,
            bishop_mobility,
            rook_mobility,
            queen_mobility,
            bishop_pair,
            rook_open_file,
            rook_semi_open_file,
            rook_on_seventh,
            knight_outpost,
            king_shield_close,
            king_shield_far,
            king_open_file_penalty,
            tempo,
        }
    }
}

/// Full tapered HCE evaluator with lockless pawn hash cache.
#[derive(Debug, Default)]
pub struct HceEvaluator {
    weights: HceWeights,
    pawn_table: PawnTable,
}

impl HceEvaluator {
    /// Creates an evaluator with custom `weights`.
    #[must_use]
    pub fn with_weights(weights: HceWeights) -> Self {
        Self {
            weights,
            pawn_table: PawnTable::default(),
        }
    }

    /// Evaluates `pos` from White's perspective (without tempo).
    #[must_use]
    pub fn evaluate_white_raw(&self, pos: &Position) -> i32 {
        let phase = game_phase(pos);
        let base_white = PestoEvaluator::evaluate_white_raw(pos);

        let mut bonus = self.evaluate_pawns_cached(pos);
        bonus += self.evaluate_pieces_and_kings(pos, Color::White);
        bonus -= self.evaluate_pieces_and_kings(pos, Color::Black);

        // Passed-pawn dynamics: king proximity, rook behind passer, unblocked & connected passers.
        bonus += self.evaluate_passed_pawn_dynamics(pos, Color::White);
        bonus -= self.evaluate_passed_pawn_dynamics(pos, Color::Black);

        let mut total = base_white + bonus.taper(phase);

        // Opposite-colored bishops pure endgame scaling.
        if is_opposite_colored_bishops_endgame(pos) {
            total = (total * 3) / 5;
        }

        // Pawnless leading-side endgame drawishness: without pawns and without a clear rook+ lead,
        // small material edges rarely win, motivating the stronger side to preserve its pawns.
        if phase <= 8 && total != 0 {
            let leading = if total > 0 {
                Color::White
            } else {
                Color::Black
            };
            if pos.piece_bb(leading, Piece::Pawn).is_empty() {
                let npm_lead =
                    non_pawn_material(pos, leading) - non_pawn_material(pos, leading.flip());
                if npm_lead < 400 {
                    total /= 4;
                }
            }
        }

        // Smooth mop-up endgame bonus: drive a lone/pawnless defending king to the edge/corner and
        // bring the winning king close to deliver checkmate cleanly (ramps smoothly over 200..400cp).
        if phase <= 6 && total.abs() > 200 {
            let (winning, losing) = if total > 0 {
                (Color::White, Color::Black)
            } else {
                (Color::Black, Color::White)
            };
            if pos.piece_bb(losing, Piece::Pawn).is_empty() {
                let win_k = pos.king_square(winning);
                let lose_k = pos.king_square(losing);
                let raw_mop =
                    center_manhattan_dist(lose_k) * 10 + (14 - manhattan_dist(win_k, lose_k)) * 4;
                let ramp = (total.abs() - 200).min(200);
                let mop_up = (raw_mop * ramp) / 200;
                if winning == Color::White {
                    total += mop_up;
                } else {
                    total -= mop_up;
                }
            }
        }

        // Smooth 50-move rule urgency decay: linearly damp scores after halfmove_clock > 20 so
        // middlegame TT lookups stay clean while quiet endgames push pawns / force progress.
        let hmc = i32::from(pos.halfmove_clock()).min(100);
        if hmc > 20 {
            total = (total * (220 - hmc)) / 200;
        }

        total
    }

    fn evaluate_pawns_cached(&self, pos: &Position) -> Score {
        let ph = pos.pawn_hash();
        if let Some(hit) = self.pawn_table.probe(ph) {
            return hit;
        }
        let s =
            self.evaluate_pawns_for(pos, Color::White) - self.evaluate_pawns_for(pos, Color::Black);
        self.pawn_table.store(ph, s);
        s
    }

    fn evaluate_pawns_for(&self, pos: &Position, us: Color) -> Score {
        let them = us.flip();
        let our_pawns = pos.piece_bb(us, Piece::Pawn);
        let their_pawns = pos.piece_bb(them, Piece::Pawn);
        let defended_by_pawns = pawn_attack_span(our_pawns, us);
        let mut score = Score::ZERO;

        for sq in our_pawns {
            let file = sq.file() as usize;
            let rel_rank = match us {
                Color::White => sq.rank() as usize,
                Color::Black => (7 - sq.rank()) as usize,
            };

            // Doubled pawn: another friendly pawn ahead on the same file.
            let ahead_on_file =
                PAWN_MASKS.passed_span[us.index()][sq.index()] & Bitboard::FILES[file];
            if (our_pawns & ahead_on_file).is_non_empty() {
                score += self.weights.doubled_pawn;
            }

            // Isolated pawn: no friendly pawns on adjacent files.
            if (our_pawns & PAWN_MASKS.adjacent_files[file]).is_empty() {
                score += self.weights.isolated_pawn;
            } else if defended_by_pawns.contains(sq) {
                score += self.weights.connected_pawn;
            }

            // Passed pawn: no enemy pawns ahead on same or adjacent files.
            if (their_pawns & PAWN_MASKS.passed_span[us.index()][sq.index()]).is_empty() {
                score += self.weights.passed_pawn[rel_rank];
            }
        }
        score
    }

    fn evaluate_passed_pawn_dynamics(&self, pos: &Position, us: Color) -> Score {
        let them = us.flip();
        let our_pawns = pos.piece_bb(us, Piece::Pawn);
        let their_pawns = pos.piece_bb(them, Piece::Pawn);
        let our_rooks = pos.piece_bb(us, Piece::Rook);
        let their_rooks = pos.piece_bb(them, Piece::Rook);
        let our_king = pos.king_square(us);
        let their_king = pos.king_square(them);
        let occ = pos.occupied();
        let our_pawn_attacks = pawn_attack_span(our_pawns, us);
        let their_pawn_attacks = pawn_attack_span(their_pawns, them);

        let mut passed_bb = Bitboard::EMPTY;
        for sq in our_pawns {
            if (their_pawns & PAWN_MASKS.passed_span[us.index()][sq.index()]).is_empty() {
                passed_bb.set(sq);
            }
        }

        let mut mg_bonus = 0i32;
        let mut eg_bonus = 0i32;
        for sq in passed_bb {
            let rel_rank = match us {
                Color::White => i32::from(sq.rank()),
                Color::Black => i32::from(7 - sq.rank()),
            };
            let stop_sq = match us {
                Color::White => Square::new(sq.raw() + 8),
                Color::Black => Square::new(sq.raw() - 8),
            };

            // King proximity to advanced passed pawns.
            if rel_rank >= 3 {
                let weight = rel_rank - 2;
                let own_dist = chebyshev_dist(our_king, sq);
                let enemy_dist = chebyshev_dist(their_king, sq);
                eg_bonus += (enemy_dist * 5 - own_dist * 3) * weight;

                // Free / unblocked passed pawn bonus when the stop square is empty and safe.
                if !occ.contains(stop_sq) && !their_pawn_attacks.contains(stop_sq) {
                    eg_bonus += weight * i32::from(self.weights.passer_unblocked_eg);
                }

                // Tarrasch's rule: friendly rook behind passer (+), enemy rook behind passer (-).
                let rear = PAWN_MASKS.rear_file_span[us.index()][sq.index()];
                if (our_rooks & rear).is_non_empty() {
                    mg_bonus += i32::from(self.weights.rook_behind_passer.mg());
                    eg_bonus += i32::from(self.weights.rook_behind_passer.eg());
                }
                if (their_rooks & rear).is_non_empty() {
                    mg_bonus += i32::from(self.weights.enemy_rook_behind_passer.mg());
                    eg_bonus += i32::from(self.weights.enemy_rook_behind_passer.eg());
                }

                // Connected or pawn-protected passed pawns are devastating in endgames.
                let adj = PAWN_MASKS.adjacent_files[sq.file() as usize];
                if our_pawn_attacks.contains(sq) || (passed_bb & adj).is_non_empty() {
                    mg_bonus += i32::from(self.weights.passer_connected.mg());
                    eg_bonus += i32::from(self.weights.passer_connected.eg()) * weight;
                }
            }
        }
        Score::new(
            mg_bonus.clamp(-400, 400) as i16,
            eg_bonus.clamp(-700, 700) as i16,
        )
    }

    fn evaluate_pieces_and_kings(&self, pos: &Position, us: Color) -> Score {
        let them = us.flip();
        let own = pos.color_bb(us);
        let occ = pos.occupied();
        let our_pawns = pos.piece_bb(us, Piece::Pawn);
        let their_pawns = pos.piece_bb(them, Piece::Pawn);
        let all_pawns = our_pawns | their_pawns;

        let our_pawn_attacks = pawn_attack_span(our_pawns, us);
        let their_pawn_attacks = pawn_attack_span(their_pawns, them);
        let mobility_area = !(own | their_pawn_attacks);

        let enemy_king = pos.king_square(them);
        let enemy_king_ring = king_attacks(enemy_king) | enemy_king.bitboard();

        let mut score = Score::ZERO;
        let mut attack_units = 0i32;
        let mut attackers_count = 0i32;

        // Bishop pair.
        let bishops = pos.piece_bb(us, Piece::Bishop);
        if bishops.count() >= 2 {
            score += self.weights.bishop_pair;
        }

        let outpost_ranks = match us {
            Color::White => Bitboard::RANK_4 | Bitboard::RANK_5 | Bitboard::RANK_6,
            Color::Black => Bitboard::RANK_5 | Bitboard::RANK_4 | Bitboard::RANK_3,
        };
        let seventh_rank = match us {
            Color::White => Bitboard::RANK_7,
            Color::Black => Bitboard::RANK_2,
        };

        // Knights: mobility, outposts, king-ring attacks.
        for sq in pos.piece_bb(us, Piece::Knight) {
            let attacks = knight_attacks(sq);
            let mob = (attacks & mobility_area).count() as i32;
            score += self.weights.knight_mobility * (mob - 4);
            if outpost_ranks.contains(sq)
                && our_pawn_attacks.contains(sq)
                && (their_pawns & PAWN_MASKS.outpost_span[us.index()][sq.index()]).is_empty()
            {
                score += self.weights.knight_outpost;
            }
            if (attacks & enemy_king_ring).is_non_empty() {
                attackers_count += 1;
                attack_units += 2;
            }
        }

        // Bishops: mobility, king-ring attacks.
        for sq in bishops {
            let attacks = bishop_attacks(sq, occ);
            let mob = (attacks & mobility_area).count() as i32;
            score += self.weights.bishop_mobility * (mob - 6);
            if (attacks & enemy_king_ring).is_non_empty() {
                attackers_count += 1;
                attack_units += 2;
            }
        }

        // Rooks: mobility, open/semi-open files, 7th rank, king-ring attacks.
        for sq in pos.piece_bb(us, Piece::Rook) {
            let attacks = rook_attacks(sq, occ);
            let mob = (attacks & mobility_area).count() as i32;
            score += self.weights.rook_mobility * (mob - 7);

            let file_bb = Bitboard::FILES[sq.file() as usize];
            if (all_pawns & file_bb).is_empty() {
                score += self.weights.rook_open_file;
            } else if (our_pawns & file_bb).is_empty() {
                score += self.weights.rook_semi_open_file;
            }

            if seventh_rank.contains(sq) {
                score += self.weights.rook_on_seventh;
            }
            if (attacks & enemy_king_ring).is_non_empty() {
                attackers_count += 1;
                attack_units += 3;
            }
        }

        // Queens: mobility, king-ring attacks.
        for sq in pos.piece_bb(us, Piece::Queen) {
            let attacks = queen_attacks(sq, occ);
            let mob = (attacks & mobility_area).count() as i32;
            score += self.weights.queen_mobility * (mob - 13);
            if (attacks & enemy_king_ring).is_non_empty() {
                attackers_count += 1;
                attack_units += 5;
            }
        }

        // King safety: middlegame attacker danger (requires >= 2 attackers for quadratic ramp).
        if attackers_count >= 2 && pos.piece_bb(us, Piece::Queen).is_non_empty() {
            let danger = (attack_units * attack_units * 2).min(300) as i16;
            score += Score::new(danger, 0);
        }

        // Friendly king pawn shield (middlegame).
        score += self.evaluate_king_shield(pos, us, our_pawns);

        score
    }

    fn evaluate_king_shield(&self, pos: &Position, us: Color, our_pawns: Bitboard) -> Score {
        let ksq = pos.king_square(us);
        let (home_rank, close_rank, far_rank) = match us {
            Color::White => (0u8, Bitboard::RANK_2, Bitboard::RANK_3),
            Color::Black => (7u8, Bitboard::RANK_7, Bitboard::RANK_6),
        };
        if ksq.rank() != home_rank {
            return Score::ZERO;
        }
        let kf = ksq.file();
        let shield_files = if kf <= 2 {
            0..=2usize
        } else if kf >= 5 {
            5..=7usize
        } else {
            return Score::ZERO;
        };

        let mut mg = 0i16;
        for f in shield_files {
            let file_bb = Bitboard::FILES[f];
            if (our_pawns & file_bb & close_rank).is_non_empty() {
                mg += self.weights.king_shield_close;
            } else if (our_pawns & file_bb & far_rank).is_non_empty() {
                mg += self.weights.king_shield_far;
            } else {
                mg += self.weights.king_open_file_penalty;
            }
        }
        Score::new(mg, 0)
    }
}

impl Evaluator for HceEvaluator {
    #[inline]
    fn evaluate(&self, pos: &Position) -> i32 {
        let white_score = self.evaluate_white_raw(pos);
        let side_score = match pos.side_to_move() {
            Color::White => white_score,
            Color::Black => -white_score,
        };
        let phase_tempo = (self.weights.tempo * (game_phase(pos) + 6)) / (MAX_PHASE + 6);
        side_score + phase_tempo
    }
}

/// All squares attacked by any pawn in `pawns` of `color`.
#[inline]
fn pawn_attack_span(pawns: Bitboard, color: Color) -> Bitboard {
    match color {
        Color::White => pawns.north_west() | pawns.north_east(),
        Color::Black => pawns.south_west() | pawns.south_east(),
    }
}

/// Chebyshev (king-move) distance between two squares.
#[inline]
const fn chebyshev_dist(a: Square, b: Square) -> i32 {
    let df = (a.file() as i32 - b.file() as i32).abs();
    let dr = (a.rank() as i32 - b.rank() as i32).abs();
    if df > dr { df } else { dr }
}

/// Manhattan distance between two squares.
#[inline]
const fn manhattan_dist(a: Square, b: Square) -> i32 {
    (a.file() as i32 - b.file() as i32).abs() + (a.rank() as i32 - b.rank() as i32).abs()
}

/// Manhattan distance of `sq` from the four center squares (`d4, e4, d5, e5`).
#[inline]
const fn center_manhattan_dist(sq: Square) -> i32 {
    let f = sq.file() as i32;
    let r = sq.rank() as i32;
    let df = if f < 3 {
        3 - f
    } else if f > 4 {
        f - 4
    } else {
        0
    };
    let dr = if r < 3 {
        3 - r
    } else if r > 4 {
        r - 4
    } else {
        0
    };
    df + dr
}

/// Non-pawn material for one side (used for structural endgame drawishness scaling).
#[inline]
fn non_pawn_material(pos: &Position, color: Color) -> i32 {
    pos.piece_bb(color, Piece::Knight).count() as i32 * 320
        + pos.piece_bb(color, Piece::Bishop).count() as i32 * 330
        + pos.piece_bb(color, Piece::Rook).count() as i32 * 500
        + pos.piece_bb(color, Piece::Queen).count() as i32 * 950
}

/// True when the only non-pawn, non-king pieces are one opposite-colored bishop per side.
#[inline]
fn is_opposite_colored_bishops_endgame(pos: &Position) -> bool {
    let other = pos.kind_bb(Piece::Knight) | pos.kind_bb(Piece::Rook) | pos.kind_bb(Piece::Queen);
    if other.is_non_empty() {
        return false;
    }
    let wb = pos.piece_bb(Color::White, Piece::Bishop);
    let bb = pos.piece_bb(Color::Black, Piece::Bishop);
    if wb.count() != 1 || bb.count() != 1 {
        return false;
    }
    let w_light = (wb & LIGHT_SQUARES).is_non_empty();
    let b_light = (bb & LIGHT_SQUARES).is_non_empty();
    w_light != b_light
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::attacks::pawn_attacks;

    #[test]
    fn weights_vector_round_trip() {
        let w = HceWeights::default();
        let flat = w.to_vec();
        let rebuilt = HceWeights::from_vec(&flat);
        assert_eq!(w, rebuilt);
    }

    #[test]
    fn startpos_hce_is_symmetric() {
        let eval = HceEvaluator::default();
        let pos = Position::startpos();
        assert_eq!(eval.evaluate_white_raw(&pos), 0);
        assert_eq!(eval.evaluate(&pos), eval.weights.tempo);
    }

    #[test]
    fn pawn_attacks_helper_matches_per_square_table() {
        let sq = Square::E4;
        assert_eq!(
            pawn_attack_span(sq.bitboard(), Color::White),
            pawn_attacks(Color::White, sq)
        );
        assert_eq!(
            pawn_attack_span(sq.bitboard(), Color::Black),
            pawn_attacks(Color::Black, sq)
        );
    }
}
