"""Game detail for the moneyline simulator: what happened in the simulated games and why.

game_breakdown(core, away, home, day, n) -> dict:
  result     win %, fair odds, average/median score, spread, total, margin buckets, close/blowout/OT %
  story      plain-English sentences about the simulations (with green/red tone)
  players    every rotation player's simulated box score (avg pts/reb/ast/3PM, 10th-90th pts range,
             minutes) + how much more/less he scored in his team's wins vs losses, + matchup score
  teams      offense and defense per game with ranks (1-30) side by side + who has the edge
  positions  what each defense allows to each position (rank) -> where the mismatches are
  splits     each team at home vs on the road (record, scored, allowed) and key players' home/road
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import OUT_STATUSES
from .sim import Simulator, american
from .view import ordinal

POS = ["PG", "SG", "SF", "PF", "C"]


def _team_games(full: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game: scored, allowed, win, home, plus box totals."""
    g = full.groupby(["game_id", "game_date", "team", "opp", "home"], as_index=False)[
        ["pts", "reb", "ast", "fg3m", "fga", "fta", "tov", "stl", "blk"]].sum()
    opp = g[["game_id", "team", "pts", "reb", "ast", "fg3m"]].rename(
        columns={"team": "opp", "pts": "pts_allowed", "reb": "reb_allowed", "ast": "ast_allowed",
                 "fg3m": "fg3m_allowed"})
    g = g.merge(opp, on=["game_id", "opp"], how="left")
    g["win"] = g["pts"] > g["pts_allowed"]
    g["pace"] = g["fga"] + 0.44 * g["fta"] + g["tov"]
    return g


TEAM_ROWS = [  # (key, label, higher_is_better_for_that_team)
    ("pts", "Points scored", True), ("pts_allowed", "Points allowed", False),
    ("fg3m", "3s made", True), ("fg3m_allowed", "3s allowed", False),
    ("reb", "Rebounds", True), ("reb_allowed", "Rebounds allowed", False),
    ("ast", "Assists", True), ("ast_allowed", "Assists allowed", False),
    ("pace", "Pace (possessions)", None),
]


def game_breakdown(core, away: str, home: str, day=None, n: int = 2000) -> dict:
    m = core.model
    ctx = core.context(day)
    sim = Simulator(m, ctx)
    a_plan, h_plan = sim.plan(away, home)
    pids = [(int(r.pid), s, "full") for p in (a_plan, h_plan) for r in p.players.itertuples()
            for s in ("reb", "ast", "fg3m")]
    r = sim.simulate_game(away, home, n, extra_legs=pids)
    aw, hm = r["away"], r["home"]
    margin = hm - aw
    home_win = margin > 0
    p_home = float(home_win.mean())

    # ---- result
    buckets = [("15+", 15, 999), ("10-14", 10, 14), ("5-9", 5, 9), ("1-4", 1, 4)]
    dist = []
    for lab, lo, hi in buckets:
        dist.append((f"{home} by {lab}", float(((margin >= lo) & (margin <= hi)).mean()), home))
    for lab, lo, hi in buckets[::-1]:
        dist.append((f"{away} by {lab}", float(((-margin >= lo) & (-margin <= hi)).mean()), away))
    result = dict(
        sims=n, away=away, home=home, p_home=p_home, p_away=1 - p_home,
        fair_home=american(p_home), fair_away=american(1 - p_home),
        away_avg=float(aw.mean()), home_avg=float(hm.mean()),
        away_med=float(np.median(aw)), home_med=float(np.median(hm)),
        spread=float(np.median(margin)), total=float(np.median(aw + hm)),
        away_range=(float(np.percentile(aw, 10)), float(np.percentile(aw, 90))),
        home_range=(float(np.percentile(hm, 10)), float(np.percentile(hm, 90))),
        close=float((np.abs(margin) <= 5).mean()), blowout=float((np.abs(margin) >= 15).mean()),
        ot=float(np.asarray(r.get("ot", np.zeros(n))).mean()), dist=dist,
        margin_hist=np.histogram(np.clip(margin, -30, 30), bins=np.arange(-30.5, 31.5, 3))[0].tolist(),
        out_away=a_plan.out, out_home=h_plan.out)

    # ---- player box scores
    ranks = core.rankings_all("full")
    rows = []
    for plan, team, opp, won in ((a_plan, away, home, ~home_win), (h_plan, home, away, home_win)):
        for p in plan.players.itertuples():
            pts = r["player_pts"].get(p.pid, np.zeros(n))
            # other stats were drawn at his normal minutes; scale to the minutes he gets in this game plan
            try:
                full_min = float(m.project(p.pid, opp, "reb", "full", ctx=ctx)["minutes"])
            except Exception:  # noqa: BLE001
                full_min = float(p.min) or 1.0
            k = min(float(p.min) / full_min, 1.0) if full_min > 0 else 1.0
            reb = r["player_stats"].get((p.pid, "reb", "full"), np.zeros(n)) * k
            ast = r["player_stats"].get((p.pid, "ast", "full"), np.zeros(n)) * k
            tpm = r["player_stats"].get((p.pid, "fg3m", "full"), np.zeros(n)) * k
            pos = core.position_of(p.name)
            score = None
            if "pts" in ranks and pos in ranks["pts"][1].columns and opp in ranks["pts"][1].index:
                rk = int(ranks["pts"][1].loc[opp, pos])
                score = round(100 * (len(ranks["pts"][1]) - rk) / (len(ranks["pts"][1]) - 1))
            swing = float(pts[won].mean() - pts[~won].mean()) if won.any() and (~won).any() else 0.0
            rows.append(dict(team=team, player=p.name, pos=pos, min=float(p.min), pts=float(pts.mean()),
                             reb=float(reb.mean()), ast=float(ast.mean()), fg3m=float(tpm.mean()),
                             pra=float((pts + reb + ast).mean()),
                             pts_lo=float(np.percentile(pts, 10)), pts_hi=float(np.percentile(pts, 90)),
                             best=float(pts.max()), swing=swing, matchup=score, status=p.status or ""))
    players = pd.DataFrame(rows).sort_values(["team", "pts"], ascending=[True, False])

    # ---- teams side by side
    full = core.full_table
    tg = _team_games(full)
    per = tg.groupby("team")[[k for k, _, _ in TEAM_ROWS]].mean()
    teams = []
    for k, lab, better_high in TEAM_ROWS:
        # rank 1 = best for that team (most scored / fewest allowed); pace: 1 = fastest
        ra = per[k].rank(ascending=(better_high is False), method="min")
        row = dict(key=k, label=lab, away=float(per.loc[away, k]), home=float(per.loc[home, k]),
                   away_rank=int(ra[away]), home_rank=int(ra[home]), better_high=better_high)
        if better_high is None:
            row["edge"] = None
        else:
            av, hv = row["away"], row["home"]
            row["edge"] = (away if av > hv else home) if better_high else (away if av < hv else home)
        teams.append(row)
    # offense vs the other defense, the key cross-matchups
    def rk(k, t):
        return int(per[k].rank(ascending=False, method="min")[t])
    cross = []
    for off, de in ((away, home), (home, away)):
        for k, kk, lab in (("pts", "pts_allowed", "scoring"), ("fg3m", "fg3m_allowed", "3-point shooting"),
                           ("reb", "reb_allowed", "rebounding"), ("ast", "ast_allowed", "ball movement")):
            o, d = rk(k, off), rk(kk, de)          # o: 1 = best offense; d: 1 = allows the most (softest)
            tone = "good" if o <= 12 and d <= 12 else "bad" if o >= 19 and d >= 19 else "info"
            n_t = len(per)
            dword = f"allows the {ordinal(d)} most" if d <= n_t / 2 else f"is the {ordinal(n_t + 1 - d)} stingiest"
            cross.append(dict(off=off, de=de, what=lab, off_rank=o, def_rank=d, tone=tone, dword=dword))

    # ---- positions: what each defense allows to each position
    positions = []
    if "pts" in ranks:
        vals, rkk = ranks["pts"]
        for p in POS:
            if p in rkk.columns:
                positions.append(dict(pos=p, away_def=int(rkk.loc[away, p]), home_def=int(rkk.loc[home, p]),
                                      away_allowed=float(vals.loc[away, p]), home_allowed=float(vals.loc[home, p])))

    # ---- home / road
    splits = {}
    for t in (away, home):
        g = tg[tg["team"] == t]
        sp = {}
        for where, flag in (("home", True), ("road", False)):
            x = g[g["home"].astype(bool) == flag]
            sp[where] = dict(games=int(len(x)), wins=int(x["win"].sum()), scored=float(x["pts"].mean()) if len(x) else 0,
                             allowed=float(x["pts_allowed"].mean()) if len(x) else 0)
        splits[t] = sp
    venue = {away: "road", home: "home"}
    psplits = []
    for t in (away, home):
        top = players[players["team"] == t].head(5)
        for p in top.itertuples():
            try:
                pid = m.find_player(p.player)
            except KeyError:
                continue
            g = full[(full["player_id"] == pid) & (full["min"] > 0)]
            hm_g, rd_g = g[g["home"].astype(bool)], g[~g["home"].astype(bool)]
            if hm_g.empty or rd_g.empty:
                continue
            psplits.append(dict(team=t, player=p.player, tonight=venue[t],
                                home_pts=float(hm_g["pts"].mean()), road_pts=float(rd_g["pts"].mean()),
                                home_reb=float(hm_g["reb"].mean()), road_reb=float(rd_g["reb"].mean()),
                                home_ast=float(hm_g["ast"].mean()), road_ast=float(rd_g["ast"].mean()),
                                home_n=len(hm_g), road_n=len(rd_g)))

    # ---- the story
    story = []
    fav, dog = (home, away) if p_home >= 0.5 else (away, home)
    pf = max(p_home, 1 - p_home)
    story.append((f"{fav} won {pf:.0%} of {n:,} simulations (fair odds {american(pf)}). Typical final: "
                  f"{away} {result['away_med']:.0f} – {home} {result['home_med']:.0f}.", "info"))
    story.append((f"{result['close']:.0%} of games were within 5 points, {result['blowout']:.0%} were 15+ point "
                  f"blowouts, {result['ot']:.0%} went to overtime.", "info"))
    for t, won in ((fav, home_win if fav == home else ~home_win),):
        if won.any() and (~won).any():
            sc = (aw if t == away else hm)
            al = (hm if t == away else aw)
            story.append((f"When {t} won, they scored {sc[won].mean():.0f} and allowed {al[won].mean():.0f}; "
                          f"when {dog} pulled the upset, {t} scored only {sc[~won].mean():.0f} and allowed "
                          f"{al[~won].mean():.0f}.", "info"))
    sw = players.reindex(players["swing"].abs().sort_values(ascending=False).index).head(3)
    for p in sw.itertuples():
        story.append((f"Swing player: {p.player} ({p.team}) scored {abs(p.swing):.1f} "
                      f"{'more' if p.swing > 0 else 'fewer'} points in {p.team} wins than in losses.", "info"))
    for c in cross:
        if c["tone"] == "good":
            story.append((f"Edge: {c['off']}'s {c['what']} ({ordinal(c['off_rank'])}) meets a {c['de']} defense that "
                          f"allows the {ordinal(c['def_rank'])} most.", "good"))
        elif c["tone"] == "bad":
            story.append((f"Tough: {c['off']}'s {c['what']} ({ordinal(c['off_rank'])}) runs into a {c['de']} defense "
                          f"that's {ordinal(31 - c['def_rank'])} best.", "bad"))
    for t in (away, home):
        sp = splits[t][venue[t]]
        other = splits[t]["road" if venue[t] == "home" else "home"]
        if sp["games"]:
            diff = (sp["scored"] - sp["allowed"]) - (other["scored"] - other["allowed"])
            story.append((f"{t} is {sp['wins']}-{sp['games'] - sp['wins']} {('at home' if venue[t] == 'home' else 'on the road')}"
                          f" (scoring {sp['scored']:.0f}, allowing {sp['allowed']:.0f}) — "
                          f"{abs(diff):.1f} points per game {'better' if diff > 0 else 'worse'} than "
                          f"{'on the road' if venue[t] == 'home' else 'at home'}.", "good" if diff > 2 else
                          "bad" if diff < -2 else "info"))
    out = [f"{t} without {', '.join(o)}" for t, o in ((away, a_plan.out), (home, h_plan.out)) if o]
    if out:
        story.append(("Injuries built in: " + "; ".join(out) + ".", "info"))
    return dict(result=result, story=story, players=players, teams=teams, cross=cross, positions=positions,
                splits=splits, psplits=psplits, n_teams=int(len(per)))
