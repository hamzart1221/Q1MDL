"""Machine learning on top of the model: track every pick, grade it, learn from the results.

Each day the model's view of every rotation player (projection + the Favorite Picks factors)
is saved to data/learn/log_<date>.csv. Once the box scores are in, each row is graded against a
book-style line (the .5 just above his season average) and, for Favorite Picks, against the
pick's own line. A logistic regression then learns how much each factor really matters and
turns the model's raw hit chance into a calibrated one (a "65%" pick should hit ~65%).

Past days are back-filled walk-forward: for each day the model is rebuilt using only games
before that day, so the results are honest (no peeking at the answers).

The calibration only switches on once there is enough evidence (MIN_DAYS graded days,
MIN_ROWS rows) AND it beats the raw model on the most recent days it wasn't trained on.
Plain numpy + scikit-learn; free to run on GitHub Actions.
"""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .model import Model, prob_over_under

MIN_DAYS = 14
MIN_ROWS = 1500
WARMUP_DAYS = 14          # don't back-fill the first two weeks of the season (too little history)
LEARN_MIN_MINUTES = 20.0  # track a wider pool than Favorite Picks (30+) so there's more to learn from
STATS = ["pts", "reb", "ast", "fg3m", "pra"]
FEATS = ["lp", "lmf", "lsim", "lb2b", "lform", "linj", "minz", "ltend"] + [f"is_{s}" for s in STATS[1:]]


def folder(data_dir) -> Path:
    p = Path(data_dir) / "learn"
    p.mkdir(parents=True, exist_ok=True)
    return p


def book_line(avg: float) -> float:
    return math.floor(avg) + 0.5


def _logit(p):
    p = np.clip(np.asarray(p, float), 0.02, 0.98)
    return np.log(p / (1 - p))


def features(df: pd.DataFrame, p_col: str = "p_over") -> pd.DataFrame:
    """Turn logged rows (or Favorite Picks candidates) into model inputs."""
    f = pd.DataFrame(index=df.index)
    f["lp"] = _logit(df[p_col])
    f["lmf"] = np.log(df["matchup"].clip(0.5, 2))
    f["lsim"] = np.log(df["sim_f"].clip(0.5, 2))
    f["lb2b"] = np.where(df["b2b"].astype(bool), np.log(df["b2b_f"].clip(0.5, 2)), 0.0)
    f["lform"] = np.log(df["form"].clip(0.5, 2))
    f["linj"] = np.log(df["inj"].fillna(1).clip(0.5, 2))
    f["minz"] = (df["minutes"] - 30) / 6
    f["ltend"] = np.log((df["tend_f"] if "tend_f" in df else pd.Series(1.0, index=df.index)).fillna(1).clip(0.5, 2))
    for s in STATS[1:]:
        f[f"is_{s}"] = (df["stat"] == s).astype(float)
    return f.fillna(0.0)


# ---------------------------------------------------------------- snapshots
def snapshot(core, day, source: str = "live") -> pd.DataFrame:
    """The model's view of every (player, stat) on `day`'s slate, plus that day's Favorite Picks."""
    c, _, ctx = core.fav_candidates(day, min_minutes=LEARN_MIN_MINUTES)
    if c.empty:
        return c
    c = c[c["stat"].isin(STATS)].copy()
    alphas, p_over = [], []
    for r in c.itertuples():
        a = core.model.project(int(r.pid), r.opp, r.stat, "full", ctx=ctx)["alpha"]
        alphas.append(a)
        p_over.append(prob_over_under(r.proj, a, book_line(r.season))[0])
    c["alpha"], c["line"], c["p_over"] = alphas, c["season"].map(book_line), p_over
    # that day's Favorite Picks (only players projected for 30+ minutes qualify)
    c["fav_side"], c["fav_rank"], c["fav_target"], c["fav_chance"] = "", np.nan, np.nan, np.nan
    try:
        fav = core._pick_favorites(c[c["minutes"] > core.FAV_MIN_MINUTES].drop(
            columns=["alpha", "line", "p_over", "fav_side", "fav_rank", "fav_target", "fav_chance"]),
            "", ctx)[0]
        for r in fav.itertuples():
            m = (c["player"] == r.player) & (c["stat"] == r.stat)
            c.loc[m, ["fav_side", "fav_rank", "fav_target", "fav_chance"]] = [r.side, r.rank, r.target,
                                                                                r.raw_chance]
    except Exception:  # noqa: BLE001 - logging still works without the picks
        pass
    c["date"] = pd.Timestamp(day).date().isoformat()
    c["source"] = source
    keep = ["date", "source", "pid", "player", "team", "opp", "stat", "minutes", "proj", "season", "line",
            "alpha", "p_over", "matchup", "opp_rank", "sim_f", "sim_n", "b2b", "b2b_f", "form", "inj", "tend_f",
            "fav_side", "fav_rank", "fav_target", "fav_chance"]
    return c[keep]


def log_today(core, day, data_dir) -> str:
    snap = snapshot(core, day, "live")
    if snap.empty:
        return f"{day}: nothing to log."
    snap.to_csv(folder(data_dir) / f"log_{pd.Timestamp(day):%Y-%m-%d}.csv", index=False)
    return f"{day}: logged {len(snap)} player-stats ({int((snap['fav_side'] != '').sum())} favorite picks)."


def backfill(core, data_dir, progress=print, max_days: int | None = None) -> int:
    """Walk-forward logs for past days that don't have one yet."""
    full = core.full_table
    if full is None or full.empty:
        return 0
    days = sorted(full["game_date"].dt.normalize().unique())
    if len(days) <= WARMUP_DAYS:
        return 0
    f = folder(data_dir)
    saved_model, done = core.model, 0
    core.ignore_injuries = True
    from . import pbp
    from .tendencies import Tendencies
    events = pbp.load(data_dir)
    try:
        for d in days[WARMUP_DAYS:]:
            d = pd.Timestamp(d)
            out = f / f"log_{d:%Y-%m-%d}.csv"
            if out.exists():
                continue
            q1_hist = core.table[core.table["game_date"] < d]
            full_hist = full[full["game_date"] < d]
            core.model = Model(q1_hist, full_hist, pos_overrides=core._pos_overrides())
            past = events[events["game_date"] < d] if len(events) else events
            core._tend_override = Tendencies(past, data_dir) if len(past) else None   # no peeking ahead
            g = full[full["game_date"].dt.normalize() == d]
            games = (g[g["home"].astype(bool)].groupby("game_id").agg(home=("team", "first"), away=("opp", "first"))
                     .reset_index(drop=True))
            games["tip"], games["status"] = "", ""
            core._schedule_cache[d.strftime("%Y-%m-%d")] = games[["away", "home", "tip", "status"]]
            snap = snapshot(core, d.date(), "backfill")
            if len(snap):
                snap.to_csv(out, index=False)
            done += 1
            progress(f"back-filled {d:%b %d}: {len(snap)} rows")
            if max_days and done >= max_days:
                break
    finally:
        core.model, core.ignore_injuries = saved_model, False
        core._tend_override = None
        core._schedule_cache.clear()
    return done


# ---------------------------------------------------------------- grading
def grade(core, data_dir) -> pd.DataFrame:
    """All logged rows with what actually happened (only players who played)."""
    files = sorted(folder(data_dir).glob("log_*.csv"))
    if not files or core.full_table is None:
        return pd.DataFrame()
    logs = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    full = core.full_table.assign(pra=lambda d: d["pts"] + d["reb"] + d["ast"])
    full = full.assign(date=full["game_date"].dt.strftime("%Y-%m-%d"))
    act = full.melt(id_vars=["date", "player_id", "min"], value_vars=STATS, var_name="stat", value_name="actual")
    g = logs.merge(act, left_on=["date", "pid", "stat"], right_on=["date", "player_id", "stat"], how="inner")
    g = g[g["min"] > 0].drop(columns=["player_id"])
    g["over_hit"] = (g["actual"] > g["line"]).astype(int)
    g["shift"] = 0
    fav = g["fav_side"].fillna("") != ""
    g["fav_hit"] = np.where(~fav, np.nan,
                            np.where(g["fav_side"] == "over", g["actual"] > g["fav_target"],
                                     g["actual"] < g["fav_target"]).astype(float))
    g.to_csv(folder(data_dir) / "graded.csv", index=False)
    return g


def expand(g: pd.DataFrame) -> pd.DataFrame:
    """Each graded row at several lines around the book line (-2 .. +1), so the learner sees the
    whole range of hit chances - Favorite Picks lines are usually a bit below the average."""
    out = []
    for k in (-2, -1, 0, 1):
        x = g.copy()
        x["line"] = x["line"] + k
        x = x[x["line"] >= 0.5]
        if k:
            x["p_over"] = [prob_over_under(m, a, L)[0] for m, a, L in zip(x["proj"], x["alpha"], x["line"])]
        x["over_hit"] = (x["actual"] > x["line"]).astype(int)
        x["shift"] = k
        out.append(x)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- the learner
class Calibrator:
    def __init__(self, info: dict | None = None):
        self.info = info or {}

    @property
    def active(self) -> bool:
        return bool(self.info.get("active"))

    def prob_over(self, df: pd.DataFrame, p_col: str = "p_over") -> np.ndarray:
        X = features(df, p_col)[self.info["feats"]].to_numpy()
        z = X @ np.array(self.info["coef"]) + self.info["intercept"]
        return 1 / (1 + np.exp(-z))


def load(data_dir) -> Calibrator:
    p = Path(data_dir) / "learn" / "calibrator.json"
    try:
        return Calibrator(json.loads(p.read_text()))
    except (OSError, ValueError):
        return Calibrator()


def _brier(p, y) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def train(graded: pd.DataFrame, data_dir) -> dict:
    from sklearn.linear_model import LogisticRegression
    info = dict(active=False, n_rows=int(len(graded)), n_days=int(graded["date"].nunique()) if len(graded) else 0,
                trained=date.today().isoformat(), feats=FEATS)
    if info["n_days"] < 6 or len(graded) < 300:
        info["note"] = "Not enough graded games yet."
        (folder(data_dir) / "calibrator.json").write_text(json.dumps(info, indent=2))
        return info
    graded = expand(graded)
    days = sorted(graded["date"].unique())
    cut = days[int(len(days) * 0.8)]
    tr, te = graded[graded["date"] < cut], graded[graded["date"] >= cut]
    X, y = features(graded), graded["over_hit"].to_numpy()

    def fit(idx):
        m = LogisticRegression(C=0.5, max_iter=500)
        m.fit(X.loc[idx].to_numpy(), y[graded.index.get_indexer(idx)])
        return m
    m = fit(tr.index)
    p_raw = te["p_over"].clip(0.02, 0.98).to_numpy()
    p_cal = m.predict_proba(X.loc[te.index].to_numpy())[:, 1]
    info["holdout_days"] = int(te["date"].nunique())
    info["brier_raw"], info["brier_cal"] = _brier(p_raw, te["over_hit"]), _brier(p_cal, te["over_hit"])
    m = fit(graded.index)                                   # final fit on everything
    info["coef"], info["intercept"] = m.coef_[0].round(5).tolist(), float(round(m.intercept_[0], 5))
    info["weights"] = dict(zip(FEATS, info["coef"]))
    enough = info["n_days"] >= MIN_DAYS and info["n_rows"] >= MIN_ROWS
    better = info["brier_cal"] < info["brier_raw"]
    info["active"] = bool(enough and better)
    info["note"] = ("Calibration ON - it beat the raw model on the latest days." if info["active"] else
                    f"Learning - switches on after {MIN_DAYS} graded days / {MIN_ROWS} rows"
                    + (" and once it beats the raw model." if enough else "."))
    (folder(data_dir) / "calibrator.json").write_text(json.dumps(info, indent=2))
    return info


# ---------------------------------------------------------------- results for the app
def results(data_dir) -> dict:
    p = folder(data_dir) / "graded.csv"
    if not p.exists():
        return {}
    g = pd.read_csv(p)
    out = {"graded": g}
    fav = g[g["fav_side"].fillna("") != ""].copy()
    if len(fav):
        fav["fav_hit"] = fav["fav_hit"].astype(float)
        out["fav_total"] = fav
        out["by_side"] = fav.groupby("fav_side")["fav_hit"].agg(["count", "mean"]).reset_index()
        out["by_stat"] = fav.groupby(["fav_side", "stat"])["fav_hit"].agg(["count", "mean"]).reset_index()
        out["by_day"] = fav.groupby(["date", "fav_side"])["fav_hit"].agg(["count", "mean"]).reset_index()
        b = pd.cut(fav["fav_chance"], [0, .55, .6, .65, .7, .75, .8, 1.0])
        out["fav_calib"] = fav.groupby(b, observed=True).agg(picks=("fav_hit", "size"),
                                                             said=("fav_chance", "mean"),
                                                             hit=("fav_hit", "mean")).reset_index()
    cal = load(data_dir)
    out["calibrator"] = cal.info
    b = pd.cut(g["p_over"], [0, .3, .4, .5, .6, .7, 1.0])
    out["calib"] = g.groupby(b, observed=True).agg(rows=("over_hit", "size"), said=("p_over", "mean"),
                                                   hit=("over_hit", "mean")).reset_index()
    return out


def run_daily(core, data_dir, day, progress=print) -> None:
    progress(f"back-filled {backfill(core, data_dir, progress)} past days")
    try:
        progress(log_today(core, day, data_dir))
    except Exception as e:  # noqa: BLE001 - e.g. no games today
        progress(f"today's log skipped: {e}")
    g = grade(core, data_dir)
    progress(f"graded {len(g)} rows over {g['date'].nunique() if len(g) else 0} days")
    info = train(g, data_dir) if len(g) else {}
    progress(f"learner: {info.get('note', 'no data')}")
