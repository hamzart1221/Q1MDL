"""Graphics for the lookup: green = favorable / likely, red = tough / unlikely.

  prop_card(...)    one bar per stat: projection vs his average, colored by the hit chance
  shot_chart(t)     half court split into 5 zones, colored by how the opponent defends each zone,
                    labeled with how much he shoots there
  tendency_bars(t)  where his assists and rebounds come from vs what the opponent allows
Every function returns a matplotlib Figure (desktop shows it as an image, the phone app with st.pyplot).
"""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .pbp import ZONES  # noqa: E402

BG, CARD, TEXT, MUTED = "#0B1020", "#141C38", "#E8ECF5", "#9AA4C2"
GREEN, RED, GRAY = "#1FB866", "#E8475B", "#5A6488"
RG = LinearSegmentedColormap.from_list("rg", [RED, "#3A4366", GREEN])
LABELS = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "fg3m": "3-pointers", "stl": "Steals",
          "blk": "Blocks", "pra": "Pts+Reb+Ast", "pa": "Pts+Ast", "pr": "Pts+Reb", "ra": "Reb+Ast", "sb": "Stl+Blk"}


def _style(fig, ax):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=MUTED)


def tone_color(value: float, lo: float, hi: float):
    """Map value onto red (lo) -> gray (middle) -> green (hi)."""
    x = (value - lo) / (hi - lo) if hi != lo else 0.5
    return RG(float(np.clip(x, 0, 1)))


# ---------------------------------------------------------------- stat bars
def prop_card(rows: list[dict], title: str = ""):
    """rows: dict(stat, proj, season, line, p_over, matchup, rank) - one horizontal bar per stat.
    Bar = projection, tick = his season average, white diamond = the line; color = chance of the over."""
    n = len(rows)
    fig, ax = plt.subplots(figsize=(7.2, 0.62 * n + 1.0), dpi=110)
    _style(fig, ax)
    for i, r in enumerate(rows[::-1]):
        top = max(r["proj"], r["season"], r.get("line") or 0) * 1.25 or 1
        frac = r["proj"] / top
        col = tone_color(r["p_over"], 0.38, 0.62)
        ax.barh(i, 1.0, color=CARD, height=0.62)
        ax.barh(i, frac, color=col, height=0.62)
        ax.plot([r["season"] / top] * 2, [i - 0.34, i + 0.34], color=TEXT, lw=1.6, alpha=0.8)
        if r.get("line") is not None:
            ax.plot(r["line"] / top, i, marker="D", color="white", ms=7, mec=BG)
        word = "OVER" if r["p_over"] >= 0.5 else "UNDER"
        pct = r["p_over"] if r["p_over"] >= 0.5 else 1 - r["p_over"]
        ax.text(-0.02, i, LABELS.get(r["stat"], r["stat"]), ha="right", va="center", color=TEXT, fontsize=10,
                fontweight="bold")
        ax.text(0.015, i, f"proj {r['proj']:.1f}  ·  avg {r['season']:.1f}", va="center", color="white",
                fontsize=8.8, fontweight="bold")
        rk = f"  ·  opp #{int(r['rank'])}" if r.get("rank") else ""
        ax.text(1.02, i, f"{word} {r['line']:g}: {pct:.0%}{rk}" if r.get("line") is not None else "",
                va="center", color=GREEN if r["p_over"] >= 0.55 else RED if r["p_over"] <= 0.45 else MUTED,
                fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=10)
    fig.text(0.01, 0.01, "bar = projection   |  white tick = season avg   ◆ = line   green = over likely, "
                         "red = under likely", color=MUTED, fontsize=7.5)
    fig.subplots_adjust(left=0.2, right=0.72, top=0.88 if title else 0.96, bottom=0.12)
    return fig


# ---------------------------------------------------------------- shot chart
def _zone_at(x, y):
    d = np.hypot(x, y - 5.25)
    z = np.full(x.shape, 2)                                     # mid-range
    z[(np.abs(x) <= 8) & (y <= 19)] = 1                         # paint
    z[d <= 4] = 0                                               # restricted area
    z[(d >= 23.75) & (y >= 14)] = 4                             # above the break
    z[(np.abs(x) >= 22) & (y < 14)] = 3                         # corners
    return z


def _court(ax):
    kw = dict(color=TEXT, lw=1.2, alpha=0.75)
    ax.plot([-25, 25, 25, -25, -25], [0, 0, 35, 35, 0], **kw)
    ax.plot([-8, -8, 8, 8], [0, 19, 19, 0], **kw)
    t = np.linspace(0, math.pi, 100)
    ax.plot(6 * np.cos(t), 19 + 6 * np.sin(t), **kw)
    ax.plot(4 * np.cos(t), 5.25 + 4 * np.sin(t), **kw)
    ax.plot([-3, 3], [4, 4], **kw)
    ax.add_patch(plt.Circle((0, 5.25), 0.75, fill=False, **kw))
    a = math.acos(22 / 23.75)
    t = np.linspace(a, math.pi - a, 120)
    ax.plot(23.75 * np.cos(t), 5.25 + 23.75 * np.sin(t), **kw)
    ax.plot([-22, -22], [0, 5.25 + 23.75 * math.sin(a)], **kw)
    ax.plot([22, 22], [0, 5.25 + 23.75 * math.sin(a)], **kw)


LABEL_AT = {"Restricted area": (0, 2.2), "Paint": (0, 13.5), "Mid-range": (-13.5, 15),
            "Corner 3": (-23.5, 6.5), "Above-break 3": (0, 31.5)}


def shot_chart(t, title: str | None = None):
    """Zones colored by the opponent's defense there (green = soft, red = tough), labeled with his
    share of shots and FG% there. Zones he rarely uses are faded."""
    sh = t.shots
    fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=110)
    _style(fig, ax)
    xs, ys = np.meshgrid(np.linspace(-25, 25, 400), np.linspace(0, 35, 280))
    zi = _zone_at(xs, ys)
    img = np.zeros(zi.shape + (4,))
    for k, z in enumerate(ZONES):
        if sh is None or len(sh) == 0 or z not in sh.index:
            col, alpha = (0.35, 0.38, 0.5, 1), 0.25
        else:
            r = sh.loc[z]
            idx = r["fg_idx"] * 0.6 + r["vol_idx"] * 0.4 if np.isfinite(r.get("fg_idx", np.nan)) else 1.0
            col = tone_color(idx, 0.85, 1.15)
            alpha = 0.25 + 0.75 * min(r["share"] / 0.35, 1)
        img[zi == k] = (col[0], col[1], col[2], alpha)
    ax.imshow(img, extent=(-25, 25, 0, 35), origin="lower", interpolation="nearest")
    _court(ax)
    for z, (x, y) in LABEL_AT.items():
        if sh is None or len(sh) == 0 or z not in sh.index:
            continue
        r = sh.loc[z]
        fg = f"{r['fg']:.0%}" if np.isfinite(r["fg"]) else "-"
        rk = f"\n{t.opp} #{int(r['fg_rank'])}" if r.get("fg_rank") is not None and np.isfinite(r.get("fg_rank")) else ""
        ax.text(x, y, f"{r['share']:.0%} of shots\n{fg} FG{rk}", ha="center", va="center", color="white",
                fontsize=8.3, fontweight="bold", linespacing=1.15,
                bbox=dict(boxstyle="round,pad=0.25", fc=(0, 0, 0, 0.35), ec="none"))
        if z == "Corner 3":
            ax.text(-x, y, f"{r['share']:.0%}\n{fg}", ha="center", va="center", color="white", fontsize=7.5,
                    bbox=dict(boxstyle="round,pad=0.2", fc=(0, 0, 0, 0.35), ec="none"))
    ax.set_xlim(-25.5, 25.5)
    ax.set_ylim(-0.5, 35.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title or f"{t.player} shot chart vs {t.opp}", color=TEXT, fontsize=12, fontweight="bold",
                 loc="left")
    fig.text(0.02, 0.02, f"Color = how {t.opp} defends each zone (green soft, red tough; rank 1 = allows the best FG%). "
                         "Brighter = he shoots there more.", color=MUTED, fontsize=7.3, wrap=True)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.07)
    return fig


# ---------------------------------------------------------------- assists / rebounds / factors
def tendency_bars(t):
    """Three small panels: matchup factors, where his assists come from, where his rebounds come from."""
    panels = [("Matchup by tendencies", None)]
    if len(t.assists):
        panels.append(("His assists by shot zone", "ast"))
    if len(t.rebounds):
        panels.append(("His rebounds by type of miss", "reb"))
    fig, axes = plt.subplots(len(panels), 1, figsize=(6.4, 2.0 * len(panels) + 0.4), dpi=110)
    axes = np.atleast_1d(axes)
    for ax, (title, kind) in zip(axes, panels):
        _style(fig, ax)
        ax.set_title(title, color=TEXT, fontsize=10.5, fontweight="bold", loc="left")
        if kind is None:
            items = [(LABELS[k], v) for k, v in t.factors.items() if k in LABELS]
            names = [a for a, _ in items]
            vals = [b - 1 for _, b in items]
            ax.barh(names[::-1], vals[::-1], color=[tone_color(1 + v, 0.88, 1.12) for v in vals[::-1]])
            ax.axvline(0, color=MUTED, lw=1)
            for i, v in enumerate(vals[::-1]):
                ax.text(v + (0.004 if v >= 0 else -0.004), i, f"x{1 + v:.2f}", va="center",
                        ha="left" if v >= 0 else "right", color=TEXT, fontsize=8.5)
            lim = max(0.08, max(abs(v) for v in vals) * 1.6) if vals else 0.1
            ax.set_xlim(-lim, lim)
            ax.set_xticks([])
        elif kind == "ast":
            a = t.assists[t.assists["ast_pg"] > 0]
            cols = [tone_color(f, 0.9, 1.1) for f in a["factor"]]
            ax.barh(a.index[::-1], a["ast_pg"][::-1], color=cols[::-1])
            for i, (z, r) in enumerate(a[::-1].iterrows()):
                rk = f"  {t.opp} #{int(r['rank'])}" if r.get("rank") is not None and np.isfinite(r["rank"]) else ""
                ax.text(r["ast_pg"], i, f" {r['ast_pg']:.1f}/g{rk}", va="center", color=TEXT, fontsize=8.5)
            ax.set_xlim(0, a["ast_pg"].max() * 1.7 if len(a) else 1)
            ax.set_xticks([])
        else:
            rb = t.rebounds
            tot = (rb["dreb_pg"] + rb["oreb_pg"])
            rb = rb[tot > 0]
            tot = tot[tot > 0]
            cols = [tone_color(f, 0.85, 1.15) for f in rb["idx"]]
            ax.barh(rb.index[::-1], rb["dreb_pg"][::-1], color=cols[::-1], label="defensive")
            ax.barh(rb.index[::-1], rb["oreb_pg"][::-1], left=rb["dreb_pg"][::-1], color=GRAY, label="offensive")
            for i, (z, r) in enumerate(rb[::-1].iterrows()):
                rk = f"  {t.opp} misses #{int(r['rank'])}" if r.get("rank") is not None and np.isfinite(r["rank"]) else ""
                ax.text(r["dreb_pg"] + r["oreb_pg"], i, f" {r['dreb_pg'] + r['oreb_pg']:.1f}/g{rk}", va="center",
                        color=TEXT, fontsize=8.5)
            ax.set_xlim(0, tot.max() * 1.9 if len(tot) else 1)
            ax.set_xticks([])
            ax.legend(loc="lower right", fontsize=7, facecolor=CARD, edgecolor=CARD, labelcolor=TEXT)
        ax.tick_params(axis="y", labelsize=8.5, colors=TEXT)
    fig.text(0.01, 0.005, "Green = favorable matchup, red = tough. Ranks: 1 = the opponent allows / produces the most.",
             color=MUTED, fontsize=7.3)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def to_png(fig, path) -> str:
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(path)
