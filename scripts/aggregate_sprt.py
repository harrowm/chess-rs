#!/usr/bin/env python3
"""Aggregate parallel fastchess shard logs into exact pentanomial Elo, nElo, LOS & LLR."""

from __future__ import annotations

import glob
import math
import re
import sys


def main() -> int:
    if len(sys.argv) < 4:
        print("Usage: aggregate_sprt.py <tc> <threads> <hash_mb> [meta_env] [logs_glob] [out_md]", file=sys.stderr)
        return 2
    tc, threads, hash_mb = sys.argv[1:4]
    meta_path = sys.argv[4] if len(sys.argv) > 4 else "bin/meta.env"
    logs_glob = sys.argv[5] if len(sys.argv) > 5 else "sprt_logs/shard-*.log"
    out_md = sys.argv[6] if len(sys.argv) > 6 else "sprt_summary.md"

    meta: dict[str, str] = {}
    with open(meta_path, encoding="utf-8") as f:
        for line in f:
            if "=" in line:
                k, v = line.strip().split("=", 1)
                meta[k] = v
    new_label = meta.get("NEW_LABEL", "New")
    base_label = meta.get("BASE_LABEL", "Base")

    wins = losses = draws = 0
    penta = [0, 0, 0, 0, 0]
    shard_count = 0
    g_re = re.compile(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)")
    p_re = re.compile(r"Ptnml\(0-2\):\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]")

    for path in sorted(glob.glob(logs_glob)):
        txt = open(path, encoding="utf-8", errors="replace").read()
        gm = g_re.findall(txt)
        pm = p_re.findall(txt)
        if not gm or not pm:
            print(f"WARNING: missing summary block in {path}", file=sys.stderr)
            continue
        _, w, l, d = map(int, gm[-1])
        p = list(map(int, pm[-1]))
        wins += w
        losses += l
        draws += d
        for i in range(5):
            penta[i] += p[i]
        shard_count += 1

    n_games = wins + losses + draws
    n_pairs = sum(penta)
    if n_games == 0 or n_pairs == 0:
        print("No games parsed!", file=sys.stderr)
        return 1

    scores = [0.0, 0.25, 0.5, 0.75, 1.0]
    mu = sum(p * s for p, s in zip(penta, scores)) / n_pairs
    var = sum(p * ((s - mu) ** 2) for p, s in zip(penta, scores)) / n_pairs
    se = math.sqrt(max(var, 1e-12) / n_pairs)

    def to_elo(x: float) -> float:
        x = max(1e-6, min(1.0 - 1e-6, x))
        return -400.0 * math.log10(1.0 / x - 1.0)

    elo = to_elo(mu)
    elo_lo = to_elo(mu - 1.959964 * se)
    elo_hi = to_elo(mu + 1.959964 * se)
    elo_err = (elo_hi - elo_lo) / 2.0

    sigma_pair = math.sqrt(max(var, 1e-12))
    nelo_scale = 800.0 / (math.log(10.0) * math.sqrt(2.0))
    nelo = nelo_scale * (mu - 0.5) / sigma_pair
    nelo_se = nelo_scale / math.sqrt(n_pairs)
    nelo_err = 1.959964 * nelo_se

    z = (mu - 0.5) / se
    los = 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))

    def nelo_llr(e0: float, e1: float) -> float:
        return ((nelo - e0) ** 2 - (nelo - e1) ** 2) / (2.0 * (nelo_se ** 2))

    def verdict(llr: float) -> str:
        if llr >= 2.944:
            return "PASS (H1)"
        if llr <= -2.944:
            return "FAIL (H0)"
        return "INCONCLUSIVE"

    llr_0_10 = nelo_llr(0.0, 10.0)
    llr_0_5 = nelo_llr(0.0, 5.0)
    llr_nr = nelo_llr(-10.0, 0.0)

    report = (
        f"## CircleCI Parallel Pentanomial SPRT: `{new_label}` vs `{base_label}`\n\n"
        f"- **Shards aggregated:** {shard_count}\n"
        f"- **Config:** `{tc}`, `Threads={threads}`, `Hash={hash_mb}MB`, `UHO_Lichess_4852_v1.epd`\n"
        f"- **Games:** `N: {n_games}` | `W: {wins}` | `L: {losses}` | `D: {draws}` (`{mu * 100:.2f}%`)\n"
        f"- **Ptnml(0-2):** `{penta}` (`{n_pairs}` pairs)\n"
        f"- **Elo (95% CI):** **`{elo:+.2f} ± {elo_err:.2f}`** (`[{elo_lo:+.2f}, {elo_hi:+.2f}]`)\n"
        f"- **nElo (95% CI):** **`{nelo:+.2f} ± {nelo_err:.2f}`** | **LOS:** **`{los:.2f}%`**\n"
        f"- **SPRT LLR `[0, 10]` (STC):** `{llr_0_10:+.2f}` — **{verdict(llr_0_10)}**\n"
        f"- **SPRT LLR `[0, 5]` (Tight STC):** `{llr_0_5:+.2f}` — **{verdict(llr_0_5)}**\n"
        f"- **SPRT LLR `[-10, 0]` (Non-Reg):** `{llr_nr:+.2f}` — **{verdict(llr_nr)}**\n"
    )
    print(report)
    with open(out_md, "w", encoding="utf-8") as out:
        out.write(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
