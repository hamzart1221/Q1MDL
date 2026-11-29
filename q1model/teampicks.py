"""Top picks per team: the best over/under props for every team on the slate, with reasons.

For every rotation player (18+ projected minutes) and five stats (points, rebounds, assists,
3-pointers, PRA) it uses tonight's book line when one is loaded on Today's Lines, otherwise his
last-10 median (roughly where books set lines). It projects the game, takes the likelier side,
turns the model's chance into a "real" chance using how its past confidence actually played out
(graded history), and ranks each team's picks. Picks whose projection is far above recent form
because of tonight's injuries ("role change") are moved down: books usually move those lines.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .model import OUT_STATUSES, components, prob_over_under
from .sim import american

STATS = ["pts", "reb", "ast", "fg3m", "pra"]
LABELS = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "fg3m": "3-Pointers", "pra": "Pts+Reb+Ast"}
MIN_MINUTES = 18
# fallback calibration (model said -> actually hit), from 24 graded days in Nov 2026
_SAID = np.array([0.5, 0.525, 0.574, 0.623, 0.672, 0.731, 0.857])
_HIT = np.array([0.5, 0.513, 0.523, 0.563, 0.608, 0.651, 0.818])


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def calibration(data_dir) -> tuple[np.ndarray, np.ndarray, str]:
    """(said, hit, note): how the model's chance on the likelier side has actually played out."""
    p = Path(data_dir) / "learn" / "graded.csv"
    try:
        g = pd.read_csv(p)
        g = g[g["line"].notna() & g["p_over"].notna() & g["actual"].notna()]
        g = g[g["actual"] != g["line"]]
        side_over = g["p_over"] >= 0.5
        conf = np.where(side_over, g["p_over"], 1 - g["p_over"])
        hit = np.where(side_over, g["actual"] > g["line"], g["actual"] < g["line"]).astype(float)
        if len(g) < 500:
            raise ValueError
        edges = np.quantile(conf, np.linspace(0, 1, 8))
        said, got = [0.5], [0.5]
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf >= lo) & (conf <= hi)
            if m.sum() >= 50:
                said.append(float(conf[m].mean()))
                got.append(float(hit[m].mean()))
        said, got = np.array(said), np.maximum.accumulate(np.array(got))   # keep it monotone
        if len(said) >= 4:
            # beyond the last bin, keep the same overall slope instead of flattening (so 80% still beats 72%)
            k = (got[-1] - 0.5) / max(said[-1] - 0.5, 1e-6)
            said = np.append(said, 1.0)
            got = np.append(got, min(got[-1] + (1.0 - said[-2]) * k, 0.95))
            return said, got, f"calibrated on {len(g):,} graded props over {g['date'].nunique()} days"
    except Exception:  # noqa: BLE001
        pass
    return _SAID, _HIT, "calibrated on the Nov 2026 graded history"


def _book_lines(core) -> dict:
    """(player name lower, stat) -> (line, over_odds, under_odds) for full-game lines on Today's Lines."""
    out = {}
    df = getattr(core, "lines", None)
    if df is None or len(df) == 0:
        return out
    for r in df.itertuples(index=False):
        if str(getattr(r, "period", "full")).lower() not in ("full", "fg", "game"):
            continue
        try:
            out[(str(r.player).strip().lower(), str(r.stat))] = (
                float(r.line), getattr(r, "over_odds", None), getattr(r, "under_odds", None))
        except (TypeError, ValueError):
            continue
    return out


def _implied(odds) -> float | None:
    try:
        o = float(odds)
    except (TypeError, ValueError):
        return None
    if np.isnan(o) or o == 0:
        return None
    return 100 / (o + 100) if o > 0 else -o / (-o + 100)


def candidates(core, day) -> tuple[pd.DataFrame, str]:
    if core.model is None or core.full_table is None:
        raise RuntimeError("Load stats first (Stats tab -> Update stats).")
    m, ctx = core.model, core.context(day)
    games, msg = core.schedule(day)
    if games is None or games.empty:
        return pd.DataFrame(), msg or "No games on this date."
    full = core.full_table.copy()
    for k in ("pra",):
        full[k] = sum(full[x] for x in components(k))
    ranks = core.rankings_all("full")
    said, hit, cal_note = calibration(core.data_dir)
    real = lambda p: float(np.interp(p, said, hit))   # noqa: E731
    books = _book_lines(core)
    venue = {}
    for g in games.itertuples():
        venue[g.away] = (g.home, False, getattr(g, "tip", ""), f"{g.away} @ {g.home}")
        venue[g.home] = (g.away, True, getattr(g, "tip", ""), f"{g.away} @ {g.home}")
    rows = []
    for team, (opp, home, tip, game) in venue.items():
        try:
            rot = m.team_rotation("full", team)
        except Exception:  # noqa: BLE001
            continue
        for pid in rot.index:
            if ctx.status(pid) in OUT_STATUSES:
                continue
            name = rot.loc[pid, "player_name"]
            log = full[(full.player_id == pid) & (full["min"] > 0)].sort_values("game_date")
            if len(log) < 5:
                continue
            for s in STATS:
                try:
                    r = m.project(int(pid), opp, s, "full", ctx=ctx)
                except Exception:  # noqa: BLE001
                    continue
                if r["minutes"] < MIN_MINUTES:
                    continue
                vals = log[s]
                book = books.get((str(name).lower(), s))
                L = book[0] if book else float(np.median(vals.tail(10)))
                if L < 0.5:
                    continue
                if s in ("reb", "ast", "fg3m") and r["season_avg"] < 2:
                    continue
                if s == "pts" and r["season_avg"] < 8:
                    continue
                pp = prob_over_under(r["mean"], r["alpha"], L)
                po, pu = pp[0], pp[1]
                tot = (po + pu) or 1.0
                po, pu = po / tot, pu / tot                       # whole-number line: pushes refunded
                side = "OVER" if po >= pu else "UNDER"
                p = max(po, pu)
                l10 = vals.tail(10)
                if side == "OVER":
                    s_hits, l10_hits = int((vals > L).sum()), int((l10 > L).sum())
                else:
                    s_hits, l10_hits = int((vals < L).sum()), int((l10 < L).sum())
                s_n, l10_n = int((vals != L).sum()), int((l10 != L).sum())
                h2h = log[log.opp == opp][s]
                ven = log[log.home.astype(bool) == home][s] if "home" in log else log.iloc[0:0][s]
                pos, rk = r["pos"], None
                base = s if s in ranks else ("pts" if s == "pra" else None)
                try:
                    if base and opp in ranks[base][1].index and pos in ranks[base][1].columns:
                        rk = int(ranks[base][1].loc[opp, pos])
                except Exception:  # noqa: BLE001
                    rk = None
                out = r.get("teammates_out", "")
                out = ", ".join(out) if isinstance(out, list) else (out or "")
                b2b = r.get("b2b", False)
                b2b = (b2b != 1.0) if isinstance(b2b, float) else bool(b2b)
                chance = real(p)
                odds = (book[1] if side == "OVER" else book[2]) if book else None
                imp = _implied(odds)
                rows.append(dict(
                    game=game, tip=tip, team=team, opp=opp, venue="HOME" if home else "ROAD",
                    player=name, pos=pos, stat=s, label=LABELS[s], side=side, line=L,
                    line_source="book" if book else "L10 median", book_odds=odds,
                    proj=float(r["mean"]), season=float(vals.mean()), l10=float(l10.mean()),
                    l10_hits=l10_hits, l10_n=l10_n, s_hits=s_hits, s_n=s_n,
                    p_model=p, chance=chance, fair_odds=american(chance),
                    edge=(chance - imp) if imp is not None else None,
                    minutes=float(r["minutes"]), season_min=float(log["min"].mean()),
                    matchup=float(r.get("matchup_factor", 1.0)), opp_rank=rk,
                    h2h=float(h2h.mean()) if len(h2h) else None, h2h_n=len(h2h),
                    venue_avg=float(ven.mean()) if len(ven) else None, venue_n=len(ven),
                    b2b=b2b, out=out, wowo=float(r.get("wowo_factor", 1.0) or 1.0),
                    wowo_n=int(r.get("wowo_games", 0) or 0)))
    return pd.DataFrame(rows), f"{msg} - {cal_note}".strip(" -")


def _why(r: dict) -> str:
    b = [f"Projects {r['proj']:.1f} vs a {r['line']:g} line ({r['proj'] - r['line']:+.1f}); "
         f"season {r['season']:.1f}, last 10 {r['l10']:.1f}."]
    word = "Over" if r["side"] == "OVER" else "Under"
    b.append(f"{word} {r['line']:g} in {r['s_hits']} of {r['s_n']} games this season "
             f"(last 10: {r['l10_hits']}/{r['l10_n']}).")
    if r["opp_rank"]:
        rk = int(r["opp_rank"])
        tone = "soft" if rk <= 10 else "tough" if rk >= 21 else "average"
        b.append(f"{r['opp']} is {_ordinal(rk)} in {r['label'].lower()} allowed to {r['pos']}s "
                 f"({tone}; matchup x{r['matchup']:.2f}).")
    b.append(f"{r['minutes']:.0f} projected min (season {r['season_min']:.0f}).")
    if r["venue_avg"] is not None and r["venue_n"] >= 3:
        b.append(f"{'Home' if r['venue'] == 'HOME' else 'Road'} avg {r['venue_avg']:.1f} in {r['venue_n']} games.")
    if r["h2h"] is not None and r["h2h_n"] >= 1:
        b.append(f"Vs {r['opp']} this season: {r['h2h']:.1f} ({r['h2h_n']} g).")
    if r["out"]:
        b.append(f"Teammates out: {r['out']}"
                 + (f" (his real split without them x{r['wowo']:.2f} over {r['wowo_n']} g)" if r["wowo_n"] else "")
                 + ".")
    if r["b2b"]:
        b.append("Back-to-back tonight.")
    if r["book_odds"] is not None and r["edge"] is not None:
        b.append(f"Book {r['book_odds']:+.0f} vs fair {r['fair_odds']}: edge {r['edge']:+.0%}.")
    if r["role_change"] == "yes":
        b.append("ROLE CHANGE: projection is far above his recent average because of tonight's injuries - "
                 "only bet it if the book's line hasn't already moved.")
    return " ".join(b)


def team_top_picks(core, day, n: int = 5) -> tuple[pd.DataFrame, str]:
    """Top n over/under picks for every team on the slate, best first within each team."""
    df, msg = candidates(core, day)
    if df.empty:
        return df, msg
    df["l10_rate"] = (df.l10_hits + 1) / (df.l10_n + 2)
    df["gap"] = (df.proj / df.l10.clip(lower=0.5) - 1).abs()
    df["role_change"] = np.where(df.gap > 0.3, "yes", "no")
    agree = ((df.l10_hits / df.l10_n.clip(lower=1) >= 0.6).astype(int)
             + (((df.side == "OVER") & (df.matchup > 1.02)) | ((df.side == "UNDER") & (df.matchup < 0.98))).astype(int))
    df["score"] = (df.chance + 0.01 * agree - np.where(df.gap > 0.3, 0.12, 0)
                   - np.where(df.minutes < 22, 0.03, 0)
                   + np.where(df.edge.notna(), df.edge.fillna(0).clip(-0.1, 0.1) * 0.5, 0))
    df = df.sort_values("score", ascending=False)
    keep = []
    for team, g in df.groupby("team", sort=False):
        per_player, picked = {}, []
        for i, r in g.iterrows():
            mine = [df.loc[j, "stat"] for j in picked if df.loc[j, "player"] == r.player]
            if len(mine) >= 2 or (mine and ("pra" in mine or r.stat == "pra")):
                continue          # max 2 per player, and never PRA + one of its parts
            picked.append(i)
            if len(picked) == n:
                break
        keep += picked
    res = df.loc[keep].copy()
    # within each team: best chance first, role-change picks last
    res = res.sort_values(["team", "role_change", "chance", "p_model"], ascending=[True, True, False, False])
    res["rank"] = res.groupby("team").cumcount() + 1
    res["pick"] = [f"{s.title()} {L:g} {lab}" for s, L, lab in zip(res.side, res.line, res.label)]
    res["chance_pct"] = (res.chance * 100).round().astype(int)
    res["why"] = [_why(r) for r in res.to_dict("records")]
    order = {g: i for i, g in enumerate(df.drop_duplicates("game")["game"])}
    res = res.sort_values(["game", "team", "rank"], key=lambda c: c.map(order) if c.name == "game" else c)
    res = res.reset_index(drop=True)
    res.insert(0, "id", [f"{t}-{k}" for t, k in zip(res.team, res["rank"])])
    nb = int((res.line_source == "book").sum())
    note = (f"{msg}. {len(res)} picks for {res.team.nunique()} teams "
            f"({int((res.side == 'OVER').sum())} overs / {int((res.side == 'UNDER').sum())} unders); "
            + (f"{nb} use your book lines, the rest use the last-10 median." if nb
               else "lines are each player's last-10 median - add book lines on the desktop Today's Lines tab to use real ones."))
    return res, note
