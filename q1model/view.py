"""Everything the redesigned Player Lookup screen shows, gathered in one call.

player_view(core, player, opp, day) -> dict with:
  header      name, team, pos, opponent, tip time, back-to-back
  summary     min/pts/ast/reb for SZN / L15 / L10 / L5 (+ % change vs season)
  log         every game this season (newest first) with all stats, for the bar chart
  proj        tonight's model mean + spread (alpha) for every stat -> instant P(over line)
  matchup     0-100 softness score per stat vs his position (100 = softest), overall label,
              the opponent's per-game allowed + rank for each stat, team baseline
  injuries    OUT/DOUBTFUL players on both teams, and his average with vs without each teammate
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import add_combos, components, prob_over_under

VIEW_STATS = ["pts", "reb", "ast", "fg3m", "stl", "blk", "pra", "pa", "pr", "ra"]
SHORT = {"pts": "PTS", "reb": "REB", "ast": "AST", "fg3m": "3PM", "stl": "STL", "blk": "BLK", "pra": "PRA",
         "pa": "P+A", "pr": "P+R", "ra": "R+A", "sb": "S+B"}
LONG = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "fg3m": "Threes", "stl": "Steals", "blk": "Blocks",
        "pra": "Pts+Reb+Ast", "pa": "Pts+Ast", "pr": "Pts+Reb", "ra": "Reb+Ast", "sb": "Stl+Blk"}
POS_WORD = {"PG": "point guard", "SG": "shooting guard", "SF": "small forward", "PF": "power forward", "C": "center"}


def ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def edge_label(score: float) -> tuple[str, str]:
    if score >= 80:
        return "Strong Edge", "good"
    if score >= 60:
        return "Edge", "good"
    if score > 40:
        return "Neutral", "info"
    if score > 20:
        return "Tough", "bad"
    return "Very Tough", "bad"


def player_view(core, player: str, opp: str | None, day=None, period: str = "full", pos: str | None = None) -> dict:
    m = core.model
    pid = m.find_player(player)
    d = m.directory.loc[pid]
    name, team = d["player_name"], core.player_team(d["player_name"])
    pos = pos or core.position_of(name)

    # ---- tonight's game
    tip, home = "", None
    try:
        games, _ = core.schedule(day)
        for g in games.itertuples():
            if team in (g.away, g.home):
                opp = opp or (g.home if g.away == team else g.away)
                tip, home = getattr(g, "tip", ""), g.home == team
                break
    except Exception:  # noqa: BLE001
        pass
    if not opp:
        raise ValueError(f"{name}'s team isn't on this date's slate - pick the opponent.")

    # ---- game log (whole season, newest first)
    tbl = core.full_table if period == "full" and core.full_table is not None else core.table
    log = add_combos(tbl[(tbl["player_id"] == pid) & (tbl["min"] > 0)].copy())
    for k in ("pa", "pr", "ra"):
        if k not in log:
            log[k] = sum(log[c] for c in components(k))
    log = log.sort_values("game_date", ascending=False).reset_index(drop=True)

    # ---- season / recent averages
    def avg(n=None):
        g = log if n is None else log.head(n)
        return {k: float(g[k].mean()) if len(g) else 0.0 for k in ("min", "pts", "ast", "reb", "fg3m")}
    szn = avg()
    summary = {}
    for key, n in (("SZN", None), ("L15", 15), ("L10", 10), ("L5", 5)):
        a = avg(n)
        summary[key] = {k: (v, (v / szn[k] - 1) if szn[k] else 0.0) for k, v in a.items()}

    # ---- projections (instant probabilities on the slider)
    ctx = core.context(day)
    proj = {}
    for s in VIEW_STATS:
        if s in m.missing.get(period, set()):
            continue
        try:
            r = m.project(pid, opp, s, period, ctx=ctx)
            proj[s] = dict(mean=float(r["mean"]), alpha=float(r["alpha"]), minutes=float(r["minutes"]),
                           matchup=float(r["matchup_factor"]), status=r.get("status", ""),
                           wowo=float(r.get("wowo_factor", 1.0)), wowo_n=int(r.get("wowo_games", 0)))
        except Exception:  # noqa: BLE001
            continue

    # ---- matchup vs his position
    ranks = core.rankings_all(period if not m.has_full or period == "q1" else "full")
    full = core.full_table if core.full_table is not None else core.table
    n_teams = None
    matchup = {}
    for s in ("pts", "reb", "ast", "fg3m", "stl", "blk"):
        if s not in ranks:
            continue
        vals, rk = ranks[s]
        if opp not in rk.index or pos not in rk.columns:
            continue
        n_teams = len(rk)
        r_ = int(rk.loc[opp, pos])
        score = round(100 * (n_teams - r_) / max(n_teams - 1, 1))
        lg = float(vals[pos].mean())
        matchup[s] = dict(rank=r_, score=score, allowed=float(vals.loc[opp, pos]), league=lg,
                          idx=float(vals.loc[opp, pos] / lg) if lg else 1.0)
    # team baseline: points allowed per game and pace proxy (shots + FTs + turnovers per game)
    ga = full[full["opp"] == opp].groupby("game_id").agg(pts=("pts", "sum"), fga=("fga", "sum"), fta=("fta", "sum"),
                                                           tov=("tov", "sum"), fg3m=("fg3m", "sum"))
    allteams = full.groupby(["opp", "game_id"]).agg(pts=("pts", "sum"), fga=("fga", "sum"), fta=("fta", "sum"),
                                                    tov=("tov", "sum"), fg3m=("fg3m", "sum")).groupby(level=0).mean()
    allteams["pace"] = allteams["fga"] + 0.44 * allteams["fta"] + allteams["tov"]
    base = {}
    if opp in allteams.index:
        for k, label in (("pts", "PTS ALLOWED"), ("pace", "PACE (POSS/G)"), ("fg3m", "3PM ALLOWED")):
            v = float(allteams.loc[opp, k])
            rnk = int(allteams[k].rank(ascending=False, method="min")[opp])
            base[k] = dict(label=label, value=v, rank=rnk,
                           word=f"{ordinal(rnk)} {'fastest' if k == 'pace' else 'most'}")
    overall = float(np.mean([v["score"] for k, v in matchup.items() if k in ("pts", "reb", "ast", "fg3m")])) \
        if matchup else 50.0

    # ---- injury report with his with/without numbers
    inj_rows = []
    try:
        it = core.injury_table()
        it = it[it["team"].isin([team, opp]) & it["status"].astype(str).str.upper().isin(
            ["OUT", "DOUBTFUL", "QUESTIONABLE", "DAY-TO-DAY"])]
        for r in it.itertuples():
            row = dict(player=r.player, team=r.team, status=str(r.status).upper(),
                       note=str(getattr(r, "note", "") or getattr(r, "detail", "") or ""))
            if r.team == team and r.player != name:
                row["split"] = _without(log, tbl, team, r.player)
            inj_rows.append(row)
    except Exception:  # noqa: BLE001
        pass

    return dict(name=name, pid=int(pid), team=team, pos=pos, opp=opp, tip=tip, home=home,
                b2b=bool(m.is_b2b(team, pd.Timestamp(day or pd.Timestamp.now().date()))),
                summary=summary, log=log, proj=proj, matchup=matchup, overall=overall, base=base,
                n_teams=n_teams or 30, injuries=inj_rows, period=period)


def _without(log: pd.DataFrame, tbl: pd.DataFrame, team: str, mate: str) -> dict | None:
    """His per-game numbers in games the teammate missed vs played."""
    mg = set(tbl[(tbl["player_name"] == mate) & (tbl["team"] == team) & (tbl["min"] > 0)]["game_id"])
    if not mg:
        return None
    mine = log[log["team"] == team]
    wo, wi = mine[~mine["game_id"].isin(mg)], mine[mine["game_id"].isin(mg)]
    if wo.empty or wi.empty:
        return None
    return dict(games=int(len(wo)), **{s: float(wo[s].mean() - wi[s].mean()) for s in VIEW_STATS if s in mine})


def p_over(view: dict, stat: str, line: float) -> float | None:
    """Model chance of the over at any line (instant - used while dragging the slider)."""
    pr = view["proj"].get(stat)
    if not pr:
        return None
    return float(prob_over_under(pr["mean"], pr["alpha"], float(line))[0])


def hit_rate(view: dict, stat: str, line: float, window: str = "L10") -> tuple[int, int]:
    g = games_for(view, window)
    if g.empty or stat not in g:
        return 0, 0
    return int((g[stat] > line).sum()), int(len(g))


def games_for(view: dict, window: str) -> pd.DataFrame:
    log = view["log"]
    if window == "H2H":
        return log[log["opp"] == view["opp"]]
    if window == "SZN":
        return log
    return log.head(int(window[1:]))


def game_matchup(core, view: dict, game_id) -> dict:
    """Everything about one past game in his log: how tough the matchup was and how he did.

    Toughness uses the opponent's season numbers vs his position (rank 1 = gives up the most =
    easiest). Expected = his season average scaled by how much that defense allows (half weight,
    like the model)."""
    period = view.get("period", "full")
    m = core.model
    log = view["log"]
    row = log[log["game_id"].astype(str) == str(game_id)]
    if row.empty:
        raise ValueError("That game isn't in his log.")
    g = row.iloc[0]
    opp, team, pos = g["opp"], g["team"], view["pos"]
    tbl = core.full_table if (period != "q1" and core.full_table is not None) else core.table
    ranks = core.rankings_all(period if not m.has_full or period == "q1" else "full")

    # ---- final score / margin and pace of that game
    gm = tbl[tbl["game_id"].astype(str) == str(game_id)]
    tot = gm.groupby("team").agg(pts=("pts", "sum"), fga=("fga", "sum"), fta=("fta", "sum"), tov=("tov", "sum"))
    score = None
    if team in tot.index and opp in tot.index:
        us, them = int(tot.loc[team, "pts"]), int(tot.loc[opp, "pts"])
        score = dict(us=us, them=them, result="W" if us > them else "L", margin=us - them)
    poss = float((tot["fga"] + 0.44 * tot["fta"] + tot["tov"]).mean()) if len(tot) else None
    allg = tbl.groupby(["team", "game_id"]).agg(fga=("fga", "sum"), fta=("fta", "sum"), tov=("tov", "sum"))
    lg_poss = float((allg["fga"] + 0.44 * allg["fta"] + allg["tov"]).mean()) if len(allg) else None

    # ---- rest: back-to-back for him / the opponent
    dates = log.sort_values("game_date")["game_date"]
    prev = dates[dates < g["game_date"]]
    rest = int((g["game_date"] - prev.iloc[-1]).days) - 1 if len(prev) else None
    od = tbl[tbl["team"] == opp].drop_duplicates("game_id")["game_date"]
    oprev = od[od < g["game_date"]]
    opp_rest = int((g["game_date"] - oprev.max()).days) - 1 if len(oprev) else None

    # ---- who was missing (regulars: 22+ min a game this season, 5+ games for that team)
    def missing(t):
        tg = tbl[(tbl["team"] == t) & (tbl["min"] > 0)]
        reg = tg.groupby("player_id").agg(name=("player_name", "last"), mpg=("min", "mean"), n=("game_id", "nunique"))
        reg = reg[(reg["mpg"] >= 22) & (reg["n"] >= 5)]
        played = set(gm[(gm["team"] == t) & (gm["min"] > 0)]["player_id"])
        # only count players who were already on the team by then
        first = tg.groupby("player_id")["game_date"].min()
        return [r["name"] for pid, r in reg.iterrows()
                if pid not in played and first.get(pid, g["game_date"]) <= g["game_date"]
                and pid != g["player_id"]]

    # ---- per-stat toughness and expected vs actual
    p = m.players[period]
    pid = g["player_id"]
    stats = []
    for s in ("pts", "reb", "ast", "fg3m", "stl", "blk", "pra"):
        if s not in log:
            continue
        base = s if s in ranks else ("pts" if s == "pra" else None)
        rk = soft = fac = None
        if base and opp in ranks[base][1].index and pos in ranks[base][1].columns:
            vals, rkt = ranks[base]
            n = len(rkt)
            rk = int(rkt.loc[opp, pos])
            soft = round(100 * (n - rk) / max(n - 1, 1))
            lg = float(vals[pos].mean())
            fac = min(1.25, max(0.8, 1 + 0.5 * (float(vals.loc[opp, pos]) / lg - 1))) if lg else 1.0
        if s == "pra":
            avg = sum(float(p.loc[pid, f"avg_{k}"]) for k in ("pts", "reb", "ast")) if pid in p.index else None
        else:
            avg = float(p.loc[pid, f"avg_{s}"]) if pid in p.index and f"avg_{s}" in p else None
        exp = avg * (fac or 1.0) if avg is not None else None
        stats.append(dict(stat=s, actual=float(g[s]), avg=avg, expected=exp, rank=rk, soft=soft,
                          n=len(ranks[base][1]) if base else 30))
    core_soft = [x["soft"] for x in stats if x["stat"] in ("pts", "reb", "ast", "fg3m") and x["soft"] is not None]
    overall = float(np.mean(core_soft)) if core_soft else 50.0
    word = ("VERY EASY" if overall >= 80 else "EASY" if overall >= 60 else "AVERAGE" if overall > 40
            else "TOUGH" if overall > 20 else "VERY TOUGH")
    mins_avg = float(p.loc[pid, "min_avg"]) if pid in p.index and "min_avg" in p else None
    fga_avg = float(log["fga"].mean()) if "fga" in log else None
    return dict(date=g["game_date"], opp=opp, team=team, home=bool(g["home"]), pos=pos, period=period,
                score=score, poss=poss, lg_poss=lg_poss, rest=rest, opp_rest=opp_rest,
                min=float(g["min"]), min_avg=mins_avg, fga=float(g.get("fga", 0)), fga_avg=fga_avg,
                fta=float(g.get("fta", 0)), tov=float(g.get("tov", 0)), starter=bool(g.get("starter", True)),
                stats=stats, overall=overall, word=word,
                mates_out=missing(team), opp_out=missing(opp), name=view["name"])


def matchup_takeaway(d: dict, focus: str = "pts") -> str:
    """One plain-English line: was it the matchup, the minutes, the shots, or the game script?"""
    st = {r["stat"]: r for r in d["stats"]}
    r = st.get(focus) or st.get("pts")
    if not r or r["expected"] is None:
        return ""
    diff = r["actual"] - r["expected"]
    name = LONG.get(r["stat"], r["stat"]).lower()
    easy = d["overall"] >= 60
    tough = d["overall"] <= 40
    lead = (f"{'Easy' if easy else 'Tough' if tough else 'Average'} matchup, and he "
            + (f"beat his expected {name} by {diff:.0f}" if diff >= 1 else
               f"fell {abs(diff):.0f} short on {name}" if diff <= -1 else f"hit his expected {name}"))
    why = []
    if d.get("min_avg") and d["min"] - d["min_avg"] <= -4:
        why.append(f"he played only {d['min']:.0f} minutes")
    elif d.get("min_avg") and d["min"] - d["min_avg"] >= 3:
        why.append(f"extra minutes ({d['min']:.0f})")
    if r["stat"] in ("pts", "pra", "fg3m") and d.get("fga_avg"):
        if d["fga"] - d["fga_avg"] <= -3:
            why.append(f"only {d['fga']:.0f} shots (usually {d['fga_avg']:.0f})")
        elif d["fga"] - d["fga_avg"] >= 3:
            why.append(f"{d['fga']:.0f} shots (usually {d['fga_avg']:.0f})")
    if d.get("score") and abs(d["score"]["margin"]) >= 18:
        why.append("it was a blowout")
    if d.get("rest") == 0:
        why.append("he was on a back-to-back")
    if d["mates_out"]:
        why.append(f"{', '.join(d['mates_out'][:2])} {'was' if len(d['mates_out']) == 1 else 'were'} out")
    return lead + (" - " + "; ".join(why) + "." if why else ".")
