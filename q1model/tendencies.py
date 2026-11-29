"""Player tendencies vs how tonight's opponent defends them.

Built from the play-by-play (pbp.py):
  * Shot profile: where he shoots (5 zones), how often, how well - vs where the opponent allows
    shots and how well opponents shoot there (ranked 1-30, 1 = softest).
  * Assists: which zones his passes turn into baskets, who he feeds - vs how many assisted
    baskets the opponent gives up in those zones.
  * Rebounds: what kind of misses he grabs (rim / mid / three, offensive / defensive) - vs how
    many of those misses the opponent produces.
  * Play types (desktop only, NBA tracking data): pick-and-roll, isolation, spot-up... vs the
    opponent's points per play allowed on each.
Each comes with a matchup factor (1.00 = neutral) and plain-English notes tagged good/bad so
the apps can show them in green / red.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .model import norm_name
from .pbp import ZONES

SHRINK_SHOTS = 25.0      # zone samples smaller than this lean toward neutral
GOOD, BAD = 1.04, 0.96   # factor thresholds for green / red
ZONE_SHORT = {"Restricted area": "at the rim", "Paint": "in the paint", "Mid-range": "from mid-range",
              "Corner 3": "corner 3s", "Above-break 3": "above-the-break 3s"}
PLAY_TYPES = {"Isolation": "isolation", "Transition": "transition", "PRBallHandler": "pick-and-roll ball handler",
              "PRRollman": "pick-and-roll roll man", "Postup": "post-ups", "Spotup": "spot-ups",
              "Handoff": "handoffs", "Cut": "cuts", "OffScreen": "off screens", "OffRebound": "putbacks"}


@dataclass
class Tendency:
    player: str
    opp: str
    shots: pd.DataFrame = field(default_factory=pd.DataFrame)     # per zone: his + opponent's numbers
    assists: pd.DataFrame = field(default_factory=pd.DataFrame)
    rebounds: pd.DataFrame = field(default_factory=pd.DataFrame)
    targets: pd.DataFrame = field(default_factory=pd.DataFrame)   # who he assists
    playtypes: pd.DataFrame = field(default_factory=pd.DataFrame)
    factors: dict = field(default_factory=dict)                   # pts / fg3m / ast / reb
    notes: list = field(default_factory=list)                     # (text, "good"|"bad"|"info")
    games: int = 0


class Tendencies:
    def __init__(self, events: pd.DataFrame, data_dir=None):
        ev = events.copy()
        ev["pkey"] = ev["player"].map(norm_name)
        ev["akey"] = ev["assister"].map(lambda s: norm_name(s) if s else "")
        self.ev = ev
        self.shots = ev[ev["kind"] == "shot"]
        self.rebs = ev[ev["kind"] == "reb"]
        self.games_by_team = self.shots.groupby("team")["game_id"].nunique()
        self._team_tables()
        self.pt_player, self.pt_team = _load_playtypes(data_dir)

    # ------------------------------------------------------------ league / team defense
    def _team_tables(self):
        s = self.shots
        g = s.groupby("opp")["game_id"].nunique().rename("games")          # games defended
        att = s.groupby(["opp", "zone"]).size().unstack(fill_value=0).reindex(columns=ZONES, fill_value=0)
        mk = s[s["made"]].groupby(["opp", "zone"]).size().unstack(fill_value=0).reindex(columns=ZONES, fill_value=0)
        ast = s[s["made"] & (s["assister"] != "")].groupby(["opp", "zone"]).size().unstack(fill_value=0) \
            .reindex(columns=ZONES, fill_value=0)
        miss = att - mk
        self.def_att = att.div(g, axis=0)                 # shots allowed per game by zone
        self.def_fg = (mk / att.replace(0, np.nan))       # FG% allowed by zone
        self.def_ast = ast.div(g, axis=0)                 # assisted baskets allowed per game by zone
        self.def_miss = miss.div(g, axis=0)               # misses opponents produce per game (rebound chances)
        tot_att, tot_mk = att.sum(), mk.sum()
        self.lg_fg = tot_mk / tot_att.replace(0, np.nan)
        self.lg_att = self.def_att.mean()
        self.lg_ast = self.def_ast.mean()
        self.lg_miss = self.def_miss.mean()
        # offensive rebounding of each team (fewer defensive-board chances against good crashers)
        r = self.rebs
        own_miss = s[~s["made"]].groupby("team").size()
        orb = r[r["reb_type"] == "off"].groupby("team").size()
        self.orb_rate = (orb / own_miss).fillna(0)

    def rank(self, table: pd.DataFrame, zone: str, opp: str) -> int | None:
        if zone not in table or opp not in table.index:
            return None
        return int(table[zone].rank(ascending=False, method="min")[opp])   # 1 = allows the most

    # ------------------------------------------------------------ one player vs one opponent
    def matchup(self, player: str, opp: str, last_games: int | None = None) -> Tendency:
        key = norm_name(player)
        t = Tendency(player, opp)
        my = self.shots[self.shots["pkey"] == key]
        if last_games:
            keep = my.drop_duplicates("game_id").sort_values("game_date").tail(last_games)["game_id"]
            my = my[my["game_id"].isin(keep)]
        games = max(my["game_id"].nunique(), 1)
        t.games = int(my["game_id"].nunique())
        if my.empty:
            t.notes.append(("No play-by-play for him yet - update stats to download it.", "info"))
            return t

        # ---- shooting
        att = my.groupby("zone").size().reindex(ZONES, fill_value=0)
        mk = my[my["made"]].groupby("zone").size().reindex(ZONES, fill_value=0)
        sh = pd.DataFrame({"att_pg": att / games, "share": att / max(att.sum(), 1),
                           "fg": mk / att.replace(0, np.nan), "lg_fg": self.lg_fg.reindex(ZONES)})
        if opp in self.def_att.index:
            sh["opp_att_pg"] = self.def_att.loc[opp].reindex(ZONES)
            sh["opp_fg"] = self.def_fg.loc[opp].reindex(ZONES)
            sh["fg_idx"] = (sh["opp_fg"] / sh["lg_fg"]).fillna(1)
            sh["vol_idx"] = (sh["opp_att_pg"] / self.lg_att.reindex(ZONES)).fillna(1)
            sh["fg_rank"] = [int(self.def_fg[z].rank(ascending=False, method="min")[opp]) for z in ZONES]
            sh["vol_rank"] = [self.rank(self.def_att, z, opp) for z in ZONES]
        else:
            sh["opp_att_pg"] = sh["opp_fg"] = np.nan
            sh["fg_idx"] = sh["vol_idx"] = 1.0
            sh["fg_rank"] = sh["vol_rank"] = None
        # shrink by how many shots he takes there (small samples -> neutral)
        w = att / (att + SHRINK_SHOTS)
        zone_f = 1 + w * ((sh["fg_idx"] * 0.6 + sh["vol_idx"] * 0.4) - 1)
        sh["zone_factor"] = zone_f
        t.shots = sh
        pts_w = sh["share"] * np.where(sh.index.str.endswith("3"), 3, 2)
        t.factors["pts"] = float((zone_f * pts_w).sum() / max(pts_w.sum(), 1e-9))
        threes = sh.loc[["Corner 3", "Above-break 3"]]
        t.factors["fg3m"] = float((threes["zone_factor"] * threes["share"]).sum() / max(threes["share"].sum(), 1e-9)) \
            if threes["share"].sum() > 0 else 1.0

        # ---- assists
        a = self.shots[(self.shots["akey"] == key) & self.shots["made"]]
        if last_games:
            a = a[a["game_id"].isin(my["game_id"].unique())]
        if len(a):
            az = a.groupby("zone").size().reindex(ZONES, fill_value=0)
            ad = pd.DataFrame({"ast_pg": az / games, "share": az / az.sum()})
            if opp in self.def_ast.index:
                ad["opp_ast_pg"] = self.def_ast.loc[opp].reindex(ZONES)
                ad["idx"] = (ad["opp_ast_pg"] / self.lg_ast.reindex(ZONES)).fillna(1)
                ad["rank"] = [self.rank(self.def_ast, z, opp) for z in ZONES]
            else:
                ad["opp_ast_pg"], ad["idx"], ad["rank"] = np.nan, 1.0, None
            wa = az / (az + SHRINK_SHOTS / 2)
            ad["factor"] = 1 + wa * (ad["idx"] - 1)
            t.assists = ad
            t.factors["ast"] = float((ad["factor"] * ad["share"]).sum())
            t.targets = (a.groupby("player").size().sort_values(ascending=False).head(5) / games).rename("per_game") \
                .to_frame()

        # ---- rebounds
        r = self.rebs[self.rebs["pkey"] == key]
        if last_games:
            r = r[r["game_id"].isin(my["game_id"].unique())]
        if len(r):
            kinds = ZONES + ["Free throw"]
            dz = r[r["reb_type"] == "def"].groupby("after_zone").size().reindex(kinds, fill_value=0)
            oz = r[r["reb_type"] == "off"].groupby("after_zone").size().reindex(kinds, fill_value=0)
            rb = pd.DataFrame({"dreb_pg": dz / games, "oreb_pg": oz / games})
            if opp in self.def_miss.index:
                # the opponent's own misses = his defensive rebound chances
                opp_miss = self.shots[(self.shots["team"] == opp) & ~self.shots["made"]]
                og = max(opp_miss["game_id"].nunique(), 1)
                om = opp_miss.groupby("zone").size().reindex(kinds, fill_value=0) / og
                lg = self.shots[~self.shots["made"]].groupby(["team", "zone"]).size().unstack(fill_value=0) \
                    .reindex(columns=kinds, fill_value=0).div(self.games_by_team, axis=0).mean()
                rb["opp_miss_pg"] = om
                rb["idx"] = (om / lg.replace(0, np.nan)).fillna(1)
                ranks = self.shots[~self.shots["made"]].groupby(["team", "zone"]).size().unstack(fill_value=0) \
                    .div(self.games_by_team, axis=0)
                rb["rank"] = [int(ranks[z].rank(ascending=False, method="min")[opp]) if z in ranks and opp in ranks.index
                              else None for z in kinds]
            else:
                rb["opp_miss_pg"], rb["idx"], rb["rank"] = np.nan, 1.0, None
            share = rb["dreb_pg"] / max(rb["dreb_pg"].sum(), 1e-9)
            dfac = float((share * rb["idx"]).sum()) if rb["dreb_pg"].sum() else 1.0
            # opponent crashing the offensive glass leaves fewer defensive boards
            orb = self.orb_rate.get(opp, self.orb_rate.mean()) if len(self.orb_rate) else 0.25
            dfac *= 1 - (orb - self.orb_rate.mean()) if len(self.orb_rate) else 1
            d_share = rb["dreb_pg"].sum() / max(rb["dreb_pg"].sum() + rb["oreb_pg"].sum(), 1e-9)
            n = len(r)
            t.factors["reb"] = float(1 + (n / (n + 40)) * ((dfac * d_share + (1 - d_share)) - 1))
            t.rebounds = rb

        # ---- play types (desktop, NBA tracking)
        if self.pt_player is not None and self.pt_team is not None:
            pp = self.pt_player[self.pt_player["pkey"] == key]
            if len(pp):
                tt = self.pt_team[self.pt_team["TEAM_ABBREVIATION"] == opp].set_index("PLAY_TYPE")
                lg_ppp = self.pt_team.groupby("PLAY_TYPE")["PPP"].mean()
                rank = self.pt_team.pivot_table(index="TEAM_ABBREVIATION", columns="PLAY_TYPE", values="PPP") \
                    .rank(ascending=False, method="min")
                pt = pp.set_index("PLAY_TYPE")[["POSS_PCT", "PPP", "POSS"]].copy()
                pt["opp_ppp"] = tt["PPP"].reindex(pt.index)
                pt["idx"] = (pt["opp_ppp"] / lg_ppp.reindex(pt.index)).fillna(1)
                pt["rank"] = [int(rank.loc[opp, p]) if opp in rank.index and p in rank else None for p in pt.index]
                t.playtypes = pt.sort_values("POSS_PCT", ascending=False)
        t.notes = self._notes(t)
        return t

    # ------------------------------------------------------------ plain English
    def _notes(self, t: Tendency) -> list:
        n = []
        sh = t.shots
        if len(sh):
            top = sh.sort_values("share", ascending=False).head(3)
            for z, r in top.iterrows():
                if r["share"] < 0.12:
                    continue
                fg = f"{r['fg']:.0%}" if pd.notna(r["fg"]) else "-"
                rk = r.get("fg_rank")
                where = f"{r['share']:.0%} of his shots are {ZONE_SHORT[z]} ({fg} made)"
                if rk is not None and pd.notna(rk):
                    tone = "good" if r["zone_factor"] >= GOOD else "bad" if r["zone_factor"] <= BAD else "info"
                    verb = {"good": "gives up a lot there", "bad": "defends it well",
                            "info": "is about average there"}[tone]
                    n.append((f"{where} - {t.opp} {verb} (#{int(rk)} in FG% allowed {ZONE_SHORT[z]}, "
                              f"{r['opp_fg']:.0%})", tone))
                else:
                    n.append((where, "info"))
        for stat, label in (("pts", "Scoring"), ("fg3m", "3-point"), ("ast", "Assist"), ("reb", "Rebound")):
            f = t.factors.get(stat)
            if f is None:
                continue
            tone = "good" if f >= GOOD else "bad" if f <= BAD else "info"
            n.append((f"{label} matchup from tendencies: x{f:.2f}", tone))
        if len(t.assists):
            top = t.assists.sort_values("share", ascending=False).iloc[0]
            z = t.assists.sort_values("share", ascending=False).index[0]
            tone = "good" if top["factor"] >= GOOD else "bad" if top["factor"] <= BAD else "info"
            n.append((f"Most of his assists ({top['share']:.0%}) are on shots {ZONE_SHORT[z]}"
                      + (f"; {t.opp} allows #{int(top['rank'])} most assisted baskets there" if pd.notna(top.get("rank"))
                         else ""), tone))
            if len(t.targets):
                n.append(("Feeds most: " + ", ".join(f"{p} ({v:.1f}/g)" for p, v in t.targets["per_game"].items()),
                          "info"))
        if len(t.rebounds):
            rb = t.rebounds
            tot = rb["dreb_pg"] + rb["oreb_pg"]
            if tot.sum() > 0:
                z = tot.idxmax()
                n.append((f"Most of his rebounds come off misses {ZONE_SHORT.get(z, 'on free throws')} "
                          f"({tot[z] / tot.sum():.0%}); {rb['oreb_pg'].sum():.1f} offensive / {rb['dreb_pg'].sum():.1f} "
                          "defensive per game", "info"))
        if len(t.playtypes):
            for p, r in t.playtypes.head(3).iterrows():
                tone = "good" if r["idx"] >= GOOD else "bad" if r["idx"] <= BAD else "info"
                rk = f" (#{int(r['rank'])} most points per play allowed)" if pd.notna(r.get("rank")) else ""
                n.append((f"{r['POSS_PCT']:.0%} of his plays are {PLAY_TYPES.get(p, p)} - {t.opp} allows "
                          f"{r['opp_ppp']:.2f} pts/play{rk}", tone))
        return n

    def summary_text(self, t: Tendency) -> list[str]:
        """Lines for the lookup write-up (🟢 favorable, 🔴 tough, • info)."""
        icon = {"good": "🟢", "bad": "🔴", "info": "•"}
        out = [f"TENDENCIES vs {t.opp} (play-by-play, {t.games} games)"]
        out += [f"  {icon[tone]} {txt}" for txt, tone in t.notes]
        return out


# ---------------------------------------------------------------- NBA play types (desktop only)
def update_playtypes(data_dir, season: str, progress=print) -> str:
    """Synergy play types from stats.nba.com: player offense + team defense (desktop only)."""
    from nba_api.stats.endpoints import synergyplaytypes as sp
    rows_p, rows_t = [], []
    for ptype in PLAY_TYPES:
        for who, grp, sink in (("P", "offensive", rows_p), ("T", "defensive", rows_t)):
            try:
                df = sp.SynergyPlayTypes(league_id="00", per_mode_simple="PerGame", play_type_nullable=ptype,
                                         player_or_team_abbreviation=who, season_type_all_star="Regular Season",
                                         season_year=season, type_grouping_nullable=grp, timeout=30).get_data_frames()[0]
                df["PLAY_TYPE"] = ptype
                sink.append(df)
            except Exception as e:  # noqa: BLE001
                progress(f"play type {ptype} ({grp}) failed: {e}")
    d = Path(data_dir)
    if rows_p:
        pd.concat(rows_p).to_csv(d / "playtypes_player.csv", index=False)
    if rows_t:
        pd.concat(rows_t).to_csv(d / "playtypes_team.csv", index=False)
    return f"Play types: {len(rows_p)} player tables, {len(rows_t)} team tables."


def _load_playtypes(data_dir):
    if data_dir is None:
        return None, None
    d = Path(data_dir)
    try:
        p = pd.read_csv(d / "playtypes_player.csv")
        t = pd.read_csv(d / "playtypes_team.csv")
        p["pkey"] = p["PLAYER_NAME"].map(norm_name)
        return p, t
    except (OSError, KeyError, ValueError):
        return None, None
