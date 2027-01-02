//! WDL, DTZ, and root move probing algorithms for Syzygy 3–7 piece tablebases.

use crate::movegen::{
    CaptureBuf, do_move, gen_captures, gen_legal, gen_pseudo_legal, is_capture, is_checkmate,
    is_in_check, is_pawn_move,
};
use crate::table::{DtzTableProbe, TableRegistry};
use crate::types::{BoardAdapter, Move, Position, RootMove, RootProbeResult, SyzygyError, Wdl};

/// Base signed DTZ offset per WDL class (`Loss = -1`, `BlessedLoss = -101`, `Draw = 0`, `CursedWin = 101`, `Win = 1`).
const WDL_TO_DTZ: [i32; 5] = [-1, -101, 0, 101, 1];

/// Converts `(rule50, dtz)` into a 50-move-adjusted [`Wdl`] outcome.
#[inline]
pub(crate) fn dtz_to_wdl(rule50: u8, dtz: i32) -> Wdl {
    let r50 = i32::from(rule50);
    if dtz > 0 {
        if dtz + r50 <= 100 {
            Wdl::Win
        } else {
            Wdl::CursedWin
        }
    } else if dtz < 0 {
        if -dtz + r50 <= 100 {
            Wdl::Loss
        } else {
            Wdl::BlessedLoss
        }
    } else {
        Wdl::Draw
    }
}

/// Probes the raw WDL table for `pos` (returning `0` for `KvK`).
fn probe_wdl_table(reg: &TableRegistry, pos: &Position) -> Result<i32, SyzygyError> {
    let key = pos.material_key();
    if key.is_kvk() {
        return Ok(0);
    }
    let entry = reg.get(key).ok_or(SyzygyError::TableNotFound)?;
    entry.probe_wdl_raw(pos, key)
}

/// Alpha-beta search over legal captures (with `pos.ep == None`).
fn probe_ab<A: BoardAdapter>(
    reg: &TableRegistry,
    pos: &Position,
    mut alpha: i32,
    beta: i32,
) -> Result<i32, SyzygyError> {
    if (pos.by_color(pos.turn.flip()) & !pos.kings) != 0 {
        let mut caps = CaptureBuf::new();
        gen_captures::<A>(pos, &mut caps);

        for &mv in caps.as_slice() {
            if !is_capture(pos, mv) {
                continue;
            }
            if let Some(next) = do_move::<A>(pos, mv) {
                let v = -probe_ab::<A>(reg, &next, -beta, -alpha)?;
                if v > alpha {
                    if v >= beta {
                        return Ok(v);
                    }
                    alpha = v;
                }
            }
        }
    }

    let v0 = probe_wdl_table(reg, pos)?;
    Ok(alpha.max(v0))
}

/// Internal WDL probe returning `(wdl_i32, from_winning_capture_or_ep)`.
pub(crate) fn probe_wdl_inner<A: BoardAdapter>(
    reg: &TableRegistry,
    pos: &Position,
) -> Result<(i32, bool), SyzygyError> {
    let mut best_cap: i32 = -3;
    let mut best_ep: i32 = -3;

    if (pos.by_color(pos.turn.flip()) & !pos.kings) != 0 || pos.ep.is_some() {
        let mut caps = CaptureBuf::new();
        gen_captures::<A>(pos, &mut caps);

        for &mv in caps.as_slice() {
            if !is_capture(pos, mv) {
                continue;
            }
            if let Some(next) = do_move::<A>(pos, mv) {
                // Note: captures never create an ep square, so `next.ep` is always `None`.
                let v = -probe_ab::<A>(reg, &next, -2, -best_cap)?;
                if v > best_cap {
                    if v == 2 {
                        return Ok((2, true));
                    }
                    if !mv.is_en_passant {
                        best_cap = v;
                    } else if v > best_ep {
                        best_ep = v;
                    }
                }
            }
        }
    }

    let v0 = probe_wdl_table(reg, pos)?;

    if best_ep > best_cap {
        if best_ep > v0 {
            return Ok((best_ep, true));
        }
        best_cap = best_ep;
    }

    if best_cap >= v0 {
        return Ok((best_cap, best_cap > 0));
    }

    // Special Syzygy rule: if the table says draw (0) and the only legal move is a losing/blessed
    // en passant capture (not in check, so without ep it would be stalemate), then ep is forced!
    if best_ep > -3 && v0 == 0 {
        let mut all = Vec::with_capacity(64);
        gen_pseudo_legal::<A>(pos, &mut all);
        let has_other_legal = all
            .into_iter()
            .any(|mv| !mv.is_en_passant && do_move::<A>(pos, mv).is_some());
        if !has_other_legal && !is_in_check::<A>(pos) {
            return Ok((best_ep, true));
        }
    }

    Ok((v0, false))
}

/// Probes the exact signed DTZ in plies (`> 0` win, `0` draw, `< 0` loss).
pub(crate) fn probe_dtz_inner<A: BoardAdapter>(
    reg: &TableRegistry,
    pos: &Position,
) -> Result<i32, SyzygyError> {
    let (wdl, from_zeroing_cap) = probe_wdl_inner::<A>(reg, pos)?;
    if wdl == 0 {
        return Ok(0);
    }
    if from_zeroing_cap {
        return Ok(WDL_TO_DTZ[(wdl + 2) as usize]);
    }

    let mut legal_moves: Option<Vec<Move>> = None;

    // For winning positions, check if any non-capture pawn move maintains the same WDL class
    // (if so, DTZ is immediately 1 or 101!).
    if wdl > 0 {
        let moves = gen_legal::<A>(pos);
        for &mv in &moves {
            if is_pawn_move(pos, mv)
                && !is_capture(pos, mv)
                && let Some(next) = do_move::<A>(pos, mv)
            {
                let (child_wdl, _) = probe_wdl_inner::<A>(reg, &next)?;
                if -child_wdl == wdl {
                    return Ok(WDL_TO_DTZ[(wdl + 2) as usize]);
                }
            }
        }
        legal_moves = Some(moves);
    }

    let key = pos.material_key();
    let entry = reg.get(key).ok_or(SyzygyError::TableNotFound)?;
    match entry.probe_dtz_raw(pos, key, wdl)? {
        DtzTableProbe::Value(dtz) => {
            let base = WDL_TO_DTZ[(wdl + 2) as usize];
            Ok(base + if wdl > 0 { dtz } else { -dtz })
        }
        DtzTableProbe::WrongSide => {
            let moves = legal_moves.unwrap_or_else(|| gen_legal::<A>(pos));
            let mut best = if wdl > 0 {
                i32::MAX
            } else {
                WDL_TO_DTZ[(wdl + 2) as usize]
            };
            for mv in moves {
                if is_capture(pos, mv) || is_pawn_move(pos, mv) {
                    continue;
                }
                if let Some(next) = do_move::<A>(pos, mv) {
                    let v = -probe_dtz_inner::<A>(reg, &next)?;
                    if v == 1 && is_checkmate::<A>(&next) {
                        best = 1;
                    } else if wdl > 0 {
                        if v > 0 && v + 1 < best {
                            best = v + 1;
                        }
                    } else if v - 1 < best {
                        best = v - 1;
                    }
                }
            }
            Ok(best)
        }
    }
}

/// Probes all legal root moves using DTZ, returning the optimal move and full sorted ranking.
pub(crate) fn probe_root_dtz_inner<A: BoardAdapter>(
    reg: &TableRegistry,
    pos: &Position,
    has_repeated: bool,
    use_rule50: bool,
) -> Result<RootProbeResult, SyzygyError> {
    let root_dtz = probe_dtz_inner::<A>(reg, pos)?;
    let root_wdl = if use_rule50 {
        dtz_to_wdl(pos.rule50, root_dtz)
    } else if root_dtz > 0 {
        Wdl::Win
    } else if root_dtz < 0 {
        Wdl::Loss
    } else {
        Wdl::Draw
    };

    let legal = gen_legal::<A>(pos);
    let cnt50 = i32::from(pos.rule50);
    let mut ranked = Vec::with_capacity(legal.len());

    for mv in legal {
        let Some(next) = do_move::<A>(pos, mv) else {
            continue;
        };
        let mut v = if root_dtz > 0 && is_checkmate::<A>(&next) {
            1
        } else if next.rule50 == 0 {
            let (child_wdl, _) = probe_wdl_inner::<A>(reg, &next)?;
            WDL_TO_DTZ[(-child_wdl + 2) as usize]
        } else {
            let child_dtz = -probe_dtz_inner::<A>(reg, &next)?;
            if child_dtz > 0 {
                child_dtz + 1
            } else if child_dtz < 0 {
                child_dtz - 1
            } else {
                0
            }
        };

        if v == 2 && is_checkmate::<A>(&next) {
            v = 1;
        }

        let wdl = if use_rule50 {
            dtz_to_wdl(pos.rule50, v)
        } else if v > 0 {
            Wdl::Win
        } else if v < 0 {
            Wdl::Loss
        } else {
            Wdl::Draw
        };

        // Standard Stockfish/Fathom DTZ rank formula (higher is strictly better).
        let tb_rank = if v > 0 {
            if use_rule50 {
                if v + cnt50 <= 99 && !has_repeated {
                    0x40000 - v
                } else {
                    0x40000 - (v + cnt50)
                }
            } else {
                0x40000 - v
            }
        } else if v < 0 {
            if use_rule50 && (-v * 2 + cnt50 < 100) {
                -0x40000 + (-v)
            } else {
                -0x40000 + (-v + cnt50)
            }
        } else {
            0
        };

        ranked.push(RootMove {
            mv,
            wdl,
            dtz: v,
            tb_rank,
        });
    }

    // Sort strictly best-first:
    // 1. Higher WDL class (Win > CursedWin > Draw > BlessedLoss > Loss)
    // 2. For wins/cursed wins: smaller positive DTZ (fastest progress to zeroing/mate)
    // 3. For losses/blessed losses: more negative DTZ (longest resistance)
    ranked.sort_by(|a, b| {
        b.wdl.cmp(&a.wdl).then_with(|| {
            if (a.dtz > 0 && b.dtz > 0) || (a.dtz < 0 && b.dtz < 0) {
                a.dtz.cmp(&b.dtz)
            } else {
                b.tb_rank.cmp(&a.tb_rank)
            }
        })
    });

    let best_move = ranked.first().map(|m| m.mv);
    Ok(RootProbeResult {
        wdl: root_wdl,
        dtz: root_dtz,
        best_move,
        moves: ranked,
    })
}

/// Probes all legal root moves using WDL only (useful when `.rtbz` DTZ tables are unavailable).
pub(crate) fn probe_root_wdl_inner<A: BoardAdapter>(
    reg: &TableRegistry,
    pos: &Position,
    use_rule50: bool,
) -> Result<Vec<RootMove>, SyzygyError> {
    const WDL_TO_RANK: [i32; 5] = [-0x40000, -0x40000 + 101, 0, 0x40000 - 101, 0x40000];
    let legal = gen_legal::<A>(pos);
    let mut ranked = Vec::with_capacity(legal.len());

    for mv in legal {
        let Some(next) = do_move::<A>(pos, mv) else {
            continue;
        };
        let (child_wdl, _) = probe_wdl_inner::<A>(reg, &next)?;
        let mut v = -child_wdl;
        if !use_rule50 {
            v = if v > 0 {
                2
            } else if v < 0 {
                -2
            } else {
                0
            };
        }
        let wdl = Wdl::from_i32(v).unwrap_or(Wdl::Draw);
        ranked.push(RootMove {
            mv,
            wdl,
            dtz: WDL_TO_DTZ[(v + 2) as usize],
            tb_rank: WDL_TO_RANK[(v + 2) as usize],
        });
    }

    ranked.sort_by_key(|a| std::cmp::Reverse(a.tb_rank));
    Ok(ranked)
}
