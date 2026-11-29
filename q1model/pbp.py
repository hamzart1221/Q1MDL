"""Play-by-play events from ESPN (works on the desktop and in the cloud).

For every game: every shot (who, made/missed, zone, distance, shot type, who assisted) and every
rebound (who, offensive/defensive, and what kind of miss it came off). Saved one file per game in
data/pbp/<espn id>.csv. Players are matched to the rest of the model by name + team.

Zones come from ESPN's play text ("makes 24-foot three point jumper", "makes driving layup"):
  Restricted area (0-4 ft, layups, dunks, tips) · Paint (5-9 ft) · Mid-range (10 ft+ twos)
  Corner 3 (threes from 22 ft or less) · Above-break 3
"""
from __future__ import annotations

import re
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ZONES = ["Restricted area", "Paint", "Mid-range", "Corner 3", "Above-break 3"]
RIM_WORDS = ("layup", "dunk", "tip", "alley", "putback", "finger roll", "lay up")
SHOT_TYPES = [("dunk", "dunk"), ("alley", "lob"), ("tip", "tip-in"), ("layup", "layup"), ("finger roll", "layup"),
              ("hook", "hook"), ("float", "floater"), ("fadeaway", "fadeaway"), ("step back", "step-back"),
              ("pullup", "pull-up"), ("pull-up", "pull-up"), ("turnaround", "turnaround"),
              ("jump", "jumper"), ("jumper", "jumper")]
COLS = ["game_id", "game_date", "period", "clock", "team", "opp", "kind", "player", "made", "value", "zone",
        "dist", "shot_type", "assister", "reb_type", "after_zone"]
DIST_RE = re.compile(r"(\d+)-foot")


def folder(data_dir) -> Path:
    p = Path(data_dir) / "pbp"
    p.mkdir(parents=True, exist_ok=True)
    return p


def zone_of(text: str) -> tuple[str, float | None]:
    t = text.lower()
    m = DIST_RE.search(t)
    dist = float(m.group(1)) if m else None
    if "three point" in t or "3-pt" in t or "3pt" in t:
        return ("Corner 3" if dist is not None and dist <= 22 else "Above-break 3"), dist
    if dist is None:
        return ("Restricted area" if any(w in t for w in RIM_WORDS) else "Paint"), dist
    if dist <= 4:
        return "Restricted area", dist
    if dist <= 9:
        return "Paint", dist
    return "Mid-range", dist


def shot_type_of(text: str) -> str:
    t = text.lower()
    for key, name in SHOT_TYPES:
        if key in t:
            return name
    return "other"


def parse(js: dict, gid: str, gdate: date) -> pd.DataFrame:
    """ESPN game summary JSON -> shot and rebound events."""
    from .feeds import team_abbr
    comp = js["header"]["competitions"][0]
    teams = {}
    for c in comp["competitors"]:
        tid = str(c.get("id") or c["team"]["id"])
        teams[tid] = team_abbr(c["team"].get("abbreviation")) or c["team"].get("abbreviation")
    names = {}
    for tb in js.get("boxscore", {}).get("players", []):
        for st in tb.get("statistics", [])[:1]:
            for a in st.get("athletes", []):
                ath = a.get("athlete") or {}
                if ath.get("id"):
                    names[str(ath["id"])] = ath.get("displayName", "")
    rows, last_miss = [], {}
    for p in js.get("plays", []):
        per = (p.get("period") or {}).get("number")
        typ = str((p.get("type") or {}).get("text", "")).lower()
        txt = str(p.get("text", ""))
        parts = [str((x.get("athlete") or {}).get("id", "")) for x in p.get("participants", [])]
        tid = str((p.get("team") or {}).get("id", ""))
        team = teams.get(tid)
        opp = next((v for k, v in teams.items() if k != tid), None)
        clock = (p.get("clock") or {}).get("displayValue", "")
        base = dict(game_id=gid, game_date=gdate.isoformat(), period=per, clock=clock, team=team, opp=opp)
        if "free throw" in typ:
            if not p.get("scoringPlay"):
                last_miss[per] = "Free throw"
            continue
        if p.get("shootingPlay"):
            zone, dist = zone_of(txt)
            made = bool(p.get("scoringPlay"))
            val = 3 if zone.endswith("3") else 2
            assister = names.get(parts[1], "") if made and len(parts) > 1 and "assist" in txt.lower() else ""
            rows.append(dict(base, kind="shot", player=names.get(parts[0], "") if parts else "", made=made,
                             value=val, zone=zone, dist=dist, shot_type=shot_type_of(txt), assister=assister,
                             reb_type="", after_zone=""))
            if not made:
                last_miss[per] = zone
            continue
        if "rebound" in typ:
            who = names.get(parts[0], "") if parts else ""
            rows.append(dict(base, kind="reb", player=who, made=False, value=0, zone="", dist=None, shot_type="",
                             assister="", reb_type="off" if "offensive" in typ else "def",
                             after_zone=last_miss.get(per, "")))
    return pd.DataFrame(rows, columns=COLS)


def update(data_dir, start: date | None = None, end: date | None = None, progress=print,
           max_days: int | None = None) -> str:
    """Download play-by-play for every finished game not saved yet (season start -> yesterday)."""
    from .espn_data import SUMMARY, _get, finished_games
    f = folder(data_dir)
    have = {x.stem for x in f.glob("*.csv")}
    end = end or (date.today() - timedelta(days=1))
    if start is None:
        y = end.year if end.month >= 8 else end.year - 1
        start = date(y, 10, 15)
    d, n, days = start, 0, 0
    while d <= end:
        try:
            ids = finished_games(d)
        except Exception as e:  # noqa: BLE001
            progress(f"{d}: schedule failed ({e})")
            ids = []
        for gid in ids:
            if gid in have:
                continue
            try:
                ev = parse(_get(SUMMARY.format(e=gid)), gid, d)
                ev.to_csv(f / f"{gid}.csv", index=False)
                n += 1
                progress(f"{d}: play-by-play for game {gid} ({len(ev)} events)")
                time.sleep(0.25)
            except Exception as e:  # noqa: BLE001
                progress(f"{d}: game {gid} play-by-play failed ({e})")
        d += timedelta(days=1)
        days += 1
        if max_days and days >= max_days:
            break
    return f"Play-by-play: added {n} games."


def load(data_dir) -> pd.DataFrame:
    files = sorted(folder(data_dir).glob("*.csv"))
    frames = [pd.read_csv(x, dtype={"game_id": str}) for x in files]
    frames = [x for x in frames if len(x)]
    if not frames:
        return pd.DataFrame(columns=COLS)
    ev = pd.concat(frames, ignore_index=True)
    ev["game_date"] = pd.to_datetime(ev["game_date"])
    ev["made"] = ev["made"].astype(str).str.lower().isin(["true", "1"])
    for c in ("player", "assister", "zone", "after_zone", "reb_type", "shot_type"):
        ev[c] = ev[c].fillna("")
    return ev
