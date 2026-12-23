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
use crate::eval::hce_tables::TUNED_PST;
use crate::eval::pawn_table::PawnTable;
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

/// Total packed `Score` parameter slots for joint PST + HCE analytical Adam Texel tuning
/// (`384` PST slots + `25` HCE feature slots = `409` slots = `818` MG/EG weights).
pub const JOINT_PARAM_SLOTS: usize = 409;

const SLOT_DOUBLED: u16 = 384;
const SLOT_ISOLATED: u16 = 385;
const SLOT_CONNECTED: u16 = 386;
const SLOT_PASSED_BASE: u16 = 387; // 387..393 for rel_rank 1..=6
const SLOT_PASSER_CONNECTED: u16 = 393;
const SLOT_ROOK_BEHIND: u16 = 394;
const SLOT_ENEMY_ROOK_BEHIND: u16 = 395;
const SLOT_KNIGHT_MOB: u16 = 396;
const SLOT_BISHOP_MOB: u16 = 397;
const SLOT_ROOK_MOB: u16 = 398;
const SLOT_QUEEN_MOB: u16 = 399;
const SLOT_BISHOP_PAIR: u16 = 400;
const SLOT_ROOK_OPEN: u16 = 401;
const SLOT_ROOK_SEMI_OPEN: u16 = 402;
const SLOT_ROOK_SEVENTH: u16 = 403;
const SLOT_KNIGHT_OUTPOST: u16 = 404;
const SLOT_SHIELD_CLOSE: u16 = 405;
const SLOT_SHIELD_FAR: u16 = 406;
const SLOT_SHIELD_OPEN: u16 = 407;
const SLOT_PASSER_UNBLOCKED: u16 = 408;

/// Sparse linear evaluation trace of one position for fast analytical Adam Texel tuning.
#[derive(Debug, Clone)]
pub struct HceTrace {
    /// Sparse `(slot_index, mg_coeff, eg_coeff)` active features (White minus Black).
    pub terms: Vec<(u16, i16, i16)>,
    /// Non-linear middlegame offset (king-ring quadratic attack danger).
    pub fixed_mg: i32,
    /// Non-linear endgame offset (king proximity to passed pawns).
    pub fixed_eg: i32,
    /// Post-taper offset (mop-up endgame king drive).
    pub fixed_post: i32,
    /// Game phase in `0..=24`.
    pub phase: i32,
    /// Endgame multiplicative scale applied before mop-up (OCB / pawnless scaling).
    pub scale_pre: f64,
    /// Post-mop-up 50-move urgency decay scale factor.
    pub scale_post: f64,
}

impl HceTrace {
    /// Evaluates this sparse trace under continuous `(mg, eg)` parameter arrays.
    #[inline]
    #[must_use]
    pub fn evaluate(
        &self,
        mg_params: &[f64; JOINT_PARAM_SLOTS],
        eg_params: &[f64; JOINT_PARAM_SLOTS],
    ) -> f64 {
        let mut mg = f64::from(self.fixed_mg);
        let mut eg = f64::from(self.fixed_eg);
        for &(slot, mc, ec) in &self.terms {
            let idx = usize::from(slot);
            mg += f64::from(mc) * mg_params[idx];
            eg += f64::from(ec) * eg_params[idx];
        }
        let p = f64::from(self.phase);
        let tapered = (mg * p + eg * (f64::from(MAX_PHASE) - p)) / f64::from(MAX_PHASE);
        (tapered * self.scale_pre + f64::from(self.fixed_post)) * self.scale_post
    }
}

/// Tunable evaluation weights (supports both scalar coordinate descent and joint PST+HCE Adam).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HceWeights {
    pub pst: [[Score; 64]; 6],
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
        // Jointly Texel-tuned (818-param L2-regularized Adam, 16k decorrelated games / 185,440
        // quiet samples, K=1.1564, L2=2e-7; Val MSE 0.056247 -> 0.055274).
        Self {
            pst: TUNED_PST,
            doubled_pawn: Score::new(-11, -22),
            isolated_pawn: Score::new(-12, -13),
            connected_pawn: Score::new(7, 10),
            passed_pawn: [
                Score::ZERO,
                Score::new(6, 13),
                Score::new(10, 21),
                Score::new(18, 40),
                Score::new(35, 65),
                Score::new(66, 101),
                Score::new(114, 170),
                Score::ZERO,
            ],
            passer_unblocked_eg: 4,
            passer_connected: Score::new(5, 6),
            rook_behind_passer: Score::new(8, 21),
            enemy_rook_behind_passer: Score::new(-9, -26),
            knight_mobility: Score::new(4, 6),
            bishop_mobility: Score::new(5, 5),
            rook_mobility: Score::new(5, 2),
            queen_mobility: Score::new(2, 4),
            bishop_pair: Score::new(28, 52),
            rook_open_file: Score::new(29, 10),
            rook_semi_open_file: Score::new(14, 17),
            rook_on_seventh: Score::new(13, 21),
            knight_outpost: Score::new(23, 16),
            king_shield_close: 16,
            king_shield_far: 7,
            king_open_file_penalty: -14,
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
            pst: TUNED_PST,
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

    /// Exports all `JOINT_PARAM_SLOTS` `(mg, eg)` weights for analytical Adam Texel tuning.
    #[must_use]
    pub fn to_joint_arrays(&self) -> ([f64; JOINT_PARAM_SLOTS], [f64; JOINT_PARAM_SLOTS]) {
        let mut mg = [0.0f64; JOINT_PARAM_SLOTS];
        let mut eg = [0.0f64; JOINT_PARAM_SLOTS];
        let mut set = |slot: u16, s: Score| {
            mg[usize::from(slot)] = f64::from(s.mg());
            eg[usize::from(slot)] = f64::from(s.eg());
        };
        for (p, table) in self.pst.iter().enumerate() {
            for (sq, &score) in table.iter().enumerate() {
                set((p * 64 + sq) as u16, score);
            }
        }
        set(SLOT_DOUBLED, self.doubled_pawn);
        set(SLOT_ISOLATED, self.isolated_pawn);
        set(SLOT_CONNECTED, self.connected_pawn);
        for (i, &score) in self.passed_pawn[1..=6].iter().enumerate() {
            set(SLOT_PASSED_BASE + i as u16, score);
        }
        set(SLOT_PASSER_CONNECTED, self.passer_connected);
        set(SLOT_ROOK_BEHIND, self.rook_behind_passer);
        set(SLOT_ENEMY_ROOK_BEHIND, self.enemy_rook_behind_passer);
        set(SLOT_KNIGHT_MOB, self.knight_mobility);
        set(SLOT_BISHOP_MOB, self.bishop_mobility);
        set(SLOT_ROOK_MOB, self.rook_mobility);
        set(SLOT_QUEEN_MOB, self.queen_mobility);
        set(SLOT_BISHOP_PAIR, self.bishop_pair);
        set(SLOT_ROOK_OPEN, self.rook_open_file);
        set(SLOT_ROOK_SEMI_OPEN, self.rook_semi_open_file);
        set(SLOT_ROOK_SEVENTH, self.rook_on_seventh);
        set(SLOT_KNIGHT_OUTPOST, self.knight_outpost);
        mg[usize::from(SLOT_SHIELD_CLOSE)] = f64::from(self.king_shield_close);
        mg[usize::from(SLOT_SHIELD_FAR)] = f64::from(self.king_shield_far);
        mg[usize::from(SLOT_SHIELD_OPEN)] = f64::from(self.king_open_file_penalty);
        eg[usize::from(SLOT_PASSER_UNBLOCKED)] = f64::from(self.passer_unblocked_eg);
        (mg, eg)
    }

    /// Reconstructs `HceWeights` from continuous `(mg, eg)` arrays produced by Adam Texel tuning.
    #[must_use]
    pub fn from_joint_arrays(
        mg: &[f64; JOINT_PARAM_SLOTS],
        eg: &[f64; JOINT_PARAM_SLOTS],
        tempo: i32,
    ) -> Self {
        let get = |slot: u16| -> Score {
            let i = usize::from(slot);
            Score::new(
                mg[i].round().clamp(-2500.0, 2500.0) as i16,
                eg[i].round().clamp(-2500.0, 2500.0) as i16,
            )
        };
        let mut pst = [[Score::ZERO; 64]; 6];
        for (p, table) in pst.iter_mut().enumerate() {
            for (sq, slot) in table.iter_mut().enumerate() {
                *slot = get((p * 64 + sq) as u16);
            }
        }
        let mut passed_pawn = [Score::ZERO; 8];
        for (i, slot) in passed_pawn[1..=6].iter_mut().enumerate() {
            *slot = get(SLOT_PASSED_BASE + i as u16);
        }
        Self {
            pst,
            doubled_pawn: get(SLOT_DOUBLED),
            isolated_pawn: get(SLOT_ISOLATED),
            connected_pawn: get(SLOT_CONNECTED),
            passed_pawn,
            passer_unblocked_eg: eg[usize::from(SLOT_PASSER_UNBLOCKED)]
                .round()
                .clamp(-100.0, 100.0) as i16,
            passer_connected: get(SLOT_PASSER_CONNECTED),
            rook_behind_passer: get(SLOT_ROOK_BEHIND),
            enemy_rook_behind_passer: get(SLOT_ENEMY_ROOK_BEHIND),
            knight_mobility: get(SLOT_KNIGHT_MOB),
            bishop_mobility: get(SLOT_BISHOP_MOB),
            rook_mobility: get(SLOT_ROOK_MOB),
            queen_mobility: get(SLOT_QUEEN_MOB),
            bishop_pair: get(SLOT_BISHOP_PAIR),
            rook_open_file: get(SLOT_ROOK_OPEN),
            rook_semi_open_file: get(SLOT_ROOK_SEMI_OPEN),
            rook_on_seventh: get(SLOT_ROOK_SEVENTH),
            knight_outpost: get(SLOT_KNIGHT_OUTPOST),
            king_shield_close: mg[usize::from(SLOT_SHIELD_CLOSE)]
                .round()
                .clamp(-200.0, 200.0) as i16,
            king_shield_far: mg[usize::from(SLOT_SHIELD_FAR)]
                .round()
                .clamp(-200.0, 200.0) as i16,
            king_open_file_penalty: mg[usize::from(SLOT_SHIELD_OPEN)]
                .round()
                .clamp(-200.0, 200.0) as i16,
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
        let mut pst_score = Score::ZERO;
        for piece in Piece::ALL {
            let table = &self.weights.pst[piece.index()];
            for sq in pos.piece_bb(Color::White, piece) {
                pst_score += table[sq.flip_rank().index()];
            }
            for sq in pos.piece_bb(Color::Black, piece) {
                pst_score -= table[sq.index()];
            }
        }

        let mut bonus = pst_score + self.evaluate_pawns_cached(pos);
        bonus += self.evaluate_pieces_and_kings(pos, Color::White);
        bonus -= self.evaluate_pieces_and_kings(pos, Color::Black);

        // Passed-pawn dynamics: king proximity, rook behind passer, unblocked & connected passers.
        bonus += self.evaluate_passed_pawn_dynamics(pos, Color::White);
        bonus -= self.evaluate_passed_pawn_dynamics(pos, Color::Black);

        let mut total = bonus.taper(phase);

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

    /// Extracts a sparse linear `HceTrace` matching `evaluate_white_raw` for Adam Texel tuning.
    #[must_use]
    pub fn extract_trace(&self, pos: &Position) -> HceTrace {
        let phase = game_phase(pos);
        let mut mg_acc = [0i16; JOINT_PARAM_SLOTS];
        let mut eg_acc = [0i16; JOINT_PARAM_SLOTS];
        let mut fixed_mg = 0i32;
        let mut fixed_eg = 0i32;

        // PST terms (White +, Black -).
        for piece in Piece::ALL {
            let base = piece.index() * 64;
            for sq in pos.piece_bb(Color::White, piece) {
                let idx = base + sq.flip_rank().index();
                mg_acc[idx] += 1;
                eg_acc[idx] += 1;
            }
            for sq in pos.piece_bb(Color::Black, piece) {
                let idx = base + sq.index();
                mg_acc[idx] -= 1;
                eg_acc[idx] -= 1;
            }
        }

        // Accumulate pawn, passed-pawn dynamics, mobility, pieces, and king safety per side.
        for (us, sign) in [(Color::White, 1i16), (Color::Black, -1i16)] {
            let them = us.flip();
            let our_pawns = pos.piece_bb(us, Piece::Pawn);
            let their_pawns = pos.piece_bb(them, Piece::Pawn);
            let all_pawns = our_pawns | their_pawns;
            let our_rooks = pos.piece_bb(us, Piece::Rook);
            let their_rooks = pos.piece_bb(them, Piece::Rook);
            let our_king = pos.king_square(us);
            let their_king = pos.king_square(them);
            let own = pos.color_bb(us);
            let occ = pos.occupied();
            let our_pawn_attacks = pawn_attack_span(our_pawns, us);
            let their_pawn_attacks = pawn_attack_span(their_pawns, them);
            let mobility_area = !(own | their_pawn_attacks);
            let enemy_king_ring = king_attacks(their_king) | their_king.bitboard();

            let mut passed_bb = Bitboard::EMPTY;
            for sq in our_pawns {
                let file = sq.file() as usize;
                let rel_rank = match us {
                    Color::White => sq.rank() as usize,
                    Color::Black => (7 - sq.rank()) as usize,
                };
                let ahead_on_file =
                    PAWN_MASKS.passed_span[us.index()][sq.index()] & Bitboard::FILES[file];
                if (our_pawns & ahead_on_file).is_non_empty() {
                    mg_acc[usize::from(SLOT_DOUBLED)] += sign;
                    eg_acc[usize::from(SLOT_DOUBLED)] += sign;
                }
                if (our_pawns & PAWN_MASKS.adjacent_files[file]).is_empty() {
                    mg_acc[usize::from(SLOT_ISOLATED)] += sign;
                    eg_acc[usize::from(SLOT_ISOLATED)] += sign;
                } else if our_pawn_attacks.contains(sq) {
                    mg_acc[usize::from(SLOT_CONNECTED)] += sign;
                    eg_acc[usize::from(SLOT_CONNECTED)] += sign;
                }
                if (their_pawns & PAWN_MASKS.passed_span[us.index()][sq.index()]).is_empty() {
                    passed_bb.set(sq);
                    if (1..=6).contains(&rel_rank) {
                        let s = usize::from(SLOT_PASSED_BASE) + rel_rank - 1;
                        mg_acc[s] += sign;
                        eg_acc[s] += sign;
                    }
                }
            }

            // Passed-pawn dynamics.
            let mut dyn_eg_fixed = 0i32;
            for sq in passed_bb {
                let rel_rank = match us {
                    Color::White => i32::from(sq.rank()),
                    Color::Black => i32::from(7 - sq.rank()),
                };
                if rel_rank >= 3 {
                    let weight = rel_rank - 2;
                    let stop_sq = match us {
                        Color::White => Square::new(sq.raw() + 8),
                        Color::Black => Square::new(sq.raw() - 8),
                    };
                    let own_dist = chebyshev_dist(our_king, sq);
                    let enemy_dist = chebyshev_dist(their_king, sq);
                    dyn_eg_fixed += (enemy_dist * 5 - own_dist * 3) * weight;

                    if !occ.contains(stop_sq) && !their_pawn_attacks.contains(stop_sq) {
                        eg_acc[usize::from(SLOT_PASSER_UNBLOCKED)] += sign * weight as i16;
                    }
                    let rear = PAWN_MASKS.rear_file_span[us.index()][sq.index()];
                    if (our_rooks & rear).is_non_empty() {
                        mg_acc[usize::from(SLOT_ROOK_BEHIND)] += sign;
                        eg_acc[usize::from(SLOT_ROOK_BEHIND)] += sign;
                    }
                    if (their_rooks & rear).is_non_empty() {
                        mg_acc[usize::from(SLOT_ENEMY_ROOK_BEHIND)] += sign;
                        eg_acc[usize::from(SLOT_ENEMY_ROOK_BEHIND)] += sign;
                    }
                    let adj = PAWN_MASKS.adjacent_files[sq.file() as usize];
                    if our_pawn_attacks.contains(sq) || (passed_bb & adj).is_non_empty() {
                        mg_acc[usize::from(SLOT_PASSER_CONNECTED)] += sign;
                        eg_acc[usize::from(SLOT_PASSER_CONNECTED)] += sign * weight as i16;
                    }
                }
            }
            fixed_eg += i32::from(sign) * dyn_eg_fixed;

            // Pieces, mobility, bishop pair, outposts, rooks, king safety & pawn shield.
            let mut attack_units = 0i32;
            let mut attackers_count = 0i32;
            let bishops = pos.piece_bb(us, Piece::Bishop);
            if bishops.count() >= 2 {
                mg_acc[usize::from(SLOT_BISHOP_PAIR)] += sign;
                eg_acc[usize::from(SLOT_BISHOP_PAIR)] += sign;
            }
            let outpost_ranks = match us {
                Color::White => Bitboard::RANK_4 | Bitboard::RANK_5 | Bitboard::RANK_6,
                Color::Black => Bitboard::RANK_5 | Bitboard::RANK_4 | Bitboard::RANK_3,
            };
            let seventh_rank = match us {
                Color::White => Bitboard::RANK_7,
                Color::Black => Bitboard::RANK_2,
            };

            for sq in pos.piece_bb(us, Piece::Knight) {
                let attacks = knight_attacks(sq);
                let mob = (attacks & mobility_area).count() as i16 - 4;
                mg_acc[usize::from(SLOT_KNIGHT_MOB)] += sign * mob;
                eg_acc[usize::from(SLOT_KNIGHT_MOB)] += sign * mob;
                if outpost_ranks.contains(sq)
                    && our_pawn_attacks.contains(sq)
                    && (their_pawns & PAWN_MASKS.outpost_span[us.index()][sq.index()]).is_empty()
                {
                    mg_acc[usize::from(SLOT_KNIGHT_OUTPOST)] += sign;
                    eg_acc[usize::from(SLOT_KNIGHT_OUTPOST)] += sign;
                }
                if (attacks & enemy_king_ring).is_non_empty() {
                    attackers_count += 1;
                    attack_units += 2;
                }
            }
            for sq in bishops {
                let attacks = bishop_attacks(sq, occ);
                let mob = (attacks & mobility_area).count() as i16 - 6;
                mg_acc[usize::from(SLOT_BISHOP_MOB)] += sign * mob;
                eg_acc[usize::from(SLOT_BISHOP_MOB)] += sign * mob;
                if (attacks & enemy_king_ring).is_non_empty() {
                    attackers_count += 1;
                    attack_units += 2;
                }
            }
            for sq in our_rooks {
                let attacks = rook_attacks(sq, occ);
                let mob = (attacks & mobility_area).count() as i16 - 7;
                mg_acc[usize::from(SLOT_ROOK_MOB)] += sign * mob;
                eg_acc[usize::from(SLOT_ROOK_MOB)] += sign * mob;
                let file_bb = Bitboard::FILES[sq.file() as usize];
                if (all_pawns & file_bb).is_empty() {
                    mg_acc[usize::from(SLOT_ROOK_OPEN)] += sign;
                    eg_acc[usize::from(SLOT_ROOK_OPEN)] += sign;
                } else if (our_pawns & file_bb).is_empty() {
                    mg_acc[usize::from(SLOT_ROOK_SEMI_OPEN)] += sign;
                    eg_acc[usize::from(SLOT_ROOK_SEMI_OPEN)] += sign;
                }
                if seventh_rank.contains(sq) {
                    mg_acc[usize::from(SLOT_ROOK_SEVENTH)] += sign;
                    eg_acc[usize::from(SLOT_ROOK_SEVENTH)] += sign;
                }
                if (attacks & enemy_king_ring).is_non_empty() {
                    attackers_count += 1;
                    attack_units += 3;
                }
            }
            for sq in pos.piece_bb(us, Piece::Queen) {
                let attacks = queen_attacks(sq, occ);
                let mob = (attacks & mobility_area).count() as i16 - 13;
                mg_acc[usize::from(SLOT_QUEEN_MOB)] += sign * mob;
                eg_acc[usize::from(SLOT_QUEEN_MOB)] += sign * mob;
                if (attacks & enemy_king_ring).is_non_empty() {
                    attackers_count += 1;
                    attack_units += 5;
                }
            }
            if attackers_count >= 2 && pos.piece_bb(us, Piece::Queen).is_non_empty() {
                fixed_mg += i32::from(sign) * (attack_units * attack_units * 2).min(300);
            }

            // Pawn shield (middlegame).
            let (home_rank, close_rank, far_rank) = match us {
                Color::White => (0u8, Bitboard::RANK_2, Bitboard::RANK_3),
                Color::Black => (7u8, Bitboard::RANK_7, Bitboard::RANK_6),
            };
            if our_king.rank() == home_rank {
                let kf = our_king.file();
                let files = if kf <= 2 {
                    Some(0..=2usize)
                } else if kf >= 5 {
                    Some(5..=7usize)
                } else {
                    None
                };
                if let Some(range) = files {
                    for f in range {
                        let file_bb = Bitboard::FILES[f];
                        if (our_pawns & file_bb & close_rank).is_non_empty() {
                            mg_acc[usize::from(SLOT_SHIELD_CLOSE)] += sign;
                        } else if (our_pawns & file_bb & far_rank).is_non_empty() {
                            mg_acc[usize::from(SLOT_SHIELD_FAR)] += sign;
                        } else {
                            mg_acc[usize::from(SLOT_SHIELD_OPEN)] += sign;
                        }
                    }
                }
            }
        }

        // Compute multiplicative scaling and mop-up offset from current baseline score.
        let (init_mg, init_eg) = self.weights.to_joint_arrays();
        let mut terms = Vec::with_capacity(48);
        for idx in 0..JOINT_PARAM_SLOTS {
            if mg_acc[idx] != 0 || eg_acc[idx] != 0 {
                terms.push((idx as u16, mg_acc[idx], eg_acc[idx]));
            }
        }
        let mut base = HceTrace {
            terms,
            fixed_mg,
            fixed_eg,
            fixed_post: 0,
            phase,
            scale_pre: 1.0,
            scale_post: 1.0,
        };
        let raw_tapered = base.evaluate(&init_mg, &init_eg).round() as i32;
        let mut scale_pre = 1.0f64;
        let mut total = raw_tapered;
        if is_opposite_colored_bishops_endgame(pos) {
            scale_pre *= 0.6;
            total = (total * 3) / 5;
        }
        if phase <= 8 && total != 0 {
            let leading = if total > 0 {
                Color::White
            } else {
                Color::Black
            };
            if pos.piece_bb(leading, Piece::Pawn).is_empty()
                && non_pawn_material(pos, leading) - non_pawn_material(pos, leading.flip()) < 400
            {
                scale_pre *= 0.25;
                total /= 4;
            }
        }
        let mut fixed_post = 0i32;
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
                fixed_post = if winning == Color::White {
                    mop_up
                } else {
                    -mop_up
                };
            }
        }
        let mut scale_post = 1.0f64;
        let hmc = i32::from(pos.halfmove_clock()).min(100);
        if hmc > 20 {
            scale_post = f64::from(220 - hmc) / 200.0;
        }
        base.fixed_post = fixed_post;
        base.scale_pre = scale_pre;
        base.scale_post = scale_post;
        base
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

        let (mg, eg) = w.to_joint_arrays();
        let rebuilt_joint = HceWeights::from_joint_arrays(&mg, &eg, w.tempo);
        assert_eq!(w, rebuilt_joint);

        // Verify sparse HceTrace matches evaluate_white_raw across diverse positions
        // (covering doubled/isolated/connected/passed pawns, Tarrasch rooks, outposts,
        // queenside/kingside shields, king-ring attacks, OCB, pawnless, and both-color mop-up).
        let eval = HceEvaluator::default();
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "6k1/5ppp/8/4N3/3P4/8/5PPP/R5K1 w - - 0 1",
            "2b1k3/8/8/3PP3/8/8/8/2B1K3 w - - 0 1",
            "7k/8/5K2/8/8/8/R7/8 w - - 25 40",
            "8/3r4/5k2/8/8/8/8/7K b - - 25 40",
            "4k3/8/8/8/4N3/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/4n3/8/8/4K3 b - - 0 1",
            "2kr4/p1pR1ppp/4P3/2p1N3/2P5/4R3/PP2rPPP/2K2Q2 w - - 0 1",
            "r4rk1/1pp2ppp/2p5/4P3/4n3/2N2Q2/PPP2PPP/2KR3R w - - 0 1",
            "6k1/4r3/4R3/3N4/2P5/4pP2/6PP/6K1 w - - 0 1",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            let trace = eval.extract_trace(&pos);
            let traced = trace.evaluate(&mg, &eg).round() as i32;
            let direct = eval.evaluate_white_raw(&pos);
            assert!(
                (traced - direct).abs() <= 2,
                "trace mismatch on {fen}: traced={traced}, direct={direct}"
            );
        }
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
