"""Q1 Model - phone / web version (runs on Streamlit Community Cloud, no PC needed).

Stats are refreshed every morning by the GitHub Action in .github/workflows/update-stats.yml
(ESPN feeds -> data/). Injuries and tonight's schedule are pulled live from ESPN.
Open the app link on your phone and use "Add to Home Screen" to get an app icon.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from q1model.core import STAT_LABELS, Core

ROOT = Path(__file__).parent
DATA = ROOT / "data"
HOME = ROOT / ".cloud_home"
ET = timezone(timedelta(hours=-5))

st.set_page_config(page_title="Q1 Model", page_icon="🏀", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""
<style>
.block-container{padding-top:1rem;padding-left:.7rem;padding-right:.7rem;max-width:900px}
.hero{background:linear-gradient(90deg,#1d428a,#c8102e);border-radius:14px;padding:12px 14px;color:#fff;margin-bottom:8px}
.hero h2{margin:0;font-size:1.3rem}.hero p{margin:.2rem 0 0;opacity:.85;font-size:.85rem}
.pk{border:1px solid rgba(128,128,128,.35);border-radius:12px;padding:9px 11px;margin:7px 0}
.pk .top{display:flex;justify-content:space-between;font-weight:700;font-size:1.02rem}
.ov{color:#1fb866}.un{color:#e8475b}.mu{opacity:.7;font-size:.8rem}
pre{font-size:11px !important;line-height:1.3 !important;white-space:pre-wrap !important}
.stTabs [data-baseweb="tab-list"]{gap:2px;overflow-x:auto}
.stTabs [data-baseweb="tab"]{padding:6px 9px;font-size:.85rem}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ model (cached)
def _data_stamp() -> float:
    f = DATA / "full_player_games.csv"
    return f.stat().st_mtime if f.exists() else 0.0


@st.cache_resource(show_spinner="Loading stats...")
def get_core(stamp: float) -> Core:
    HOME.mkdir(exist_ok=True)
    c = Core(home=HOME, data_dir=DATA)
    c.load_model()
    try:
        c.refresh_injuries()
    except Exception:  # noqa: BLE001 - app still works without the live report
        pass
    return c


core = get_core(_data_stamp())
if core.model is None:
    st.error("No stats yet. On GitHub open Actions → 'Update stats' → Run workflow, wait ~10 minutes, "
             "then reload this page.")
    st.stop()


@st.cache_data(ttl=1800, show_spinner=False)
def refresh_injuries(_bucket: int) -> str:
    try:
        return core.refresh_injuries()
    except Exception as e:  # noqa: BLE001
        return f"Injury refresh failed: {e}"


inj_msg = refresh_injuries(int(datetime.now().timestamp() // 1800))   # every 30 minutes

# ------------------------------------------------------------------ header + date
today = datetime.now(ET).date()
last = core.table["game_date"].max() if core.table is not None and len(core.table) else None
day = st.date_input("Slate date", today, label_visibility="collapsed")
st.markdown(f"<div class='hero'><h2>🏀 Q1 Model · {day:%a %b %d}</h2>"
            f"<p>Stats through {last:%b %d} · {inj_msg}</p></div>", unsafe_allow_html=True)

STAT_KEYS = list(STAT_LABELS)
tabs = st.tabs(["★ Picks", "🏀 Top 5/team", "🔍 Lookup", "📈 Best spots", "🎲 Parlay", "🏟 Games", "📊 Results", "🩹 Injuries"])


def switch_tab(i: int) -> None:
    """Best effort: click tab i in the page (Streamlit can't switch tabs itself)."""
    try:
        import streamlit.components.v1 as components
        components.html("<script>const t=window.parent.document.querySelectorAll('button[role=tab]');"
                        f"if(t.length>{i}){{t[{i}].click();window.parent.scrollTo(0,0);}}</script>", height=0)
    except Exception:  # noqa: BLE001
        pass


def stat_name(k: str) -> str:
    return STAT_LABELS.get(k, k)


# ------------------------------------------------------------------ ★ favorite picks
@st.cache_data(ttl=1800, show_spinner="Finding today's picks...")
def favs(day_s: str, stamp: float, _bucket: int):
    return core.favorite_picks(day_s)


with tabs[0]:
    try:
        fp, msg = favs(str(day), _data_stamp(), int(datetime.now().timestamp() // 1800))
    except Exception as e:  # noqa: BLE001
        fp, msg = pd.DataFrame(), str(e)
    st.caption(f"{msg}. Over = highest line he clears ~60% of the time; Under = lowest line he stays under "
               "~60%. A better book line is even better.")
    if len(fp):
        side = st.radio("Show", ["Overs", "Unders"], horizontal=True, label_visibility="collapsed")
        sub = fp[fp["side"] == ("over" if side == "Overs" else "under")]
        cls = "ov" if side == "Overs" else "un"
        for r in sub.itertuples():
            st.markdown(
                f"<div class='pk'><div class='top'><span class='{cls}'>{r.side[0].upper()}{r.rank}. {r.player}"
                f"</span><span>{r.chance:.0%}</span></div><div class='top'><span class='{cls}'>{r.pick}</span>"
                f"<span class='mu'>proj {r.proj:.1f} · avg {r.season:.1f}"
                + (f" · model {r.raw_chance:.0%}→learned {r.chance:.0%}" if abs(r.chance - r.raw_chance) > 0.005
                   else "") + "</span></div>"
                f"<div class='mu'>{r.team} vs {r.opp} · {r.why}</div></div>", unsafe_allow_html=True)
        if st.button(f"➕ Add these {side.lower()} to the parlay", use_container_width=True):
            st.session_state.setdefault("legs", [])
            for r in sub.itertuples():
                st.session_state["legs"].append(dict(type="prop", player=r.player, stat=r.stat, period="full",
                                                     side=r.side, line=float(r.target)))
            st.success("Added - open the 🎲 Parlay tab.")


# ------------------------------------------------------------------ 🏀 top 5 per team
@st.cache_data(ttl=1800, show_spinner="Ranking every team's best props...")
def team5(day_s: str, stamp: float, _bucket: int):
    return core.team_top_picks(day_s)


with tabs[1]:
    try:
        t5, msg = team5(str(day), _data_stamp(), int(datetime.now().timestamp() // 1800))
    except Exception as e:  # noqa: BLE001
        t5, msg = pd.DataFrame(), str(e)
    st.caption(f"{msg} Chance is adjusted by how the model's past picks actually hit. Fair odds: a book "
               "price better than fair is value. Yellow = ROLE CHANGE (books usually move those lines).")
    if len(t5):
        c1, c2 = st.columns(2)
        g = c1.selectbox("Game", ["All games"] + list(dict.fromkeys(t5["game"])), key="t5_game")
        sd = c2.radio("Show", ["Both", "Overs", "Unders"], horizontal=True, key="t5_side")
        best = st.toggle("Sort by best chance overall", key="t5_best")
        v = t5 if g == "All games" else t5[t5["game"] == g]
        if sd != "Both":
            v = v[v["side"] == ("OVER" if sd == "Overs" else "UNDER")]
        if best:
            v = v.sort_values(["role_change", "chance"], ascending=[True, False])
        cur = None
        for r in v.itertuples():
            head = f"{r.team} ({'home' if r.venue == 'HOME' else 'road'}) vs {r.opp} · {r.tip}"
            if not best and head != cur:
                st.markdown(f"#### {head}")
                cur = head
            cls = "ov" if r.side == "OVER" else "un"
            flag = "<span style='color:#E0B000;font-weight:700'>ROLE CHANGE · </span>" if r.role_change == "yes" else ""
            label = f"#{r.rank} {r.player}" if not best else f"{r.player} ({r.team})"
            st.markdown(
                f"<div class='pk'><div class='top'><span class='{cls}'>{label}</span>"
                f"<span>{r.chance_pct}% · fair {r.fair_odds}</span></div>"
                f"<div class='top'><span class='{cls}'>{r.pick}</span>"
                f"<span class='mu'>proj {r.proj:.1f} · L10 {r.l10:.1f} · {r.minutes:.0f} min</span></div>"
                f"<div class='mu'>{flag}{r.why}</div></div>", unsafe_allow_html=True)
        pick_ids = st.multiselect("Add picks to the parlay", list(v["id"] + " · " + v["player"] + " " + v["pick"]),
                                  key="t5_add")
        if pick_ids and st.button("➕ Add to parlay", use_container_width=True, key="t5_btn"):
            st.session_state.setdefault("legs", [])
            ids = [x.split(" · ")[0] for x in pick_ids]
            for r in t5[t5["id"].isin(ids)].itertuples():
                st.session_state["legs"].append(dict(type="prop", player=r.player, stat=r.stat, period="full",
                                                     side=r.side.lower(), line=float(r.line)))
            st.success("Added - open the 🎲 Parlay tab.")
        st.download_button("⬇ Download CSV", t5.to_csv(index=False).encode(), f"top5_per_team_{day}.csv",
                           use_container_width=True)


# ------------------------------------------------------------------ 🔍 lookup
def _grad(t: float) -> str:
    """tough (pink) -> orange -> yellow -> green (easy)."""
    stops = [(0, (255, 46, 138)), (0.35, (255, 122, 61)), (0.55, (245, 197, 24)), (1, (63, 210, 122))]
    t = min(max(t, 0.0), 1.0)
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if t <= b:
            k = (t - a) / (b - a)
            return "#" + "".join(f"{int(ca[i] + (cb[i] - ca[i]) * k):02x}" for i in range(3))
    return "#3fd27a"


def game_matchup_card(d: dict, focus: str) -> None:
    """One past game: how tough the matchup was and how he did (same as the desktop popup)."""
    from q1model import view as V
    where = "vs" if d["home"] else "@"
    vc = _grad(d["overall"] / 100)
    sc = d.get("score")
    score = (f"<span style='color:{'#1fb866' if sc['result'] == 'W' else '#e8475b'};font-weight:700'>"
             f"{sc['result']} {sc['us']}-{sc['them']} ({sc['margin']:+d})</span>") if sc else ""
    html = [f"<div class='pk'><div class='top'><span class='mu'>{d['date']:%a %b %d} · {d['team']} {where} "
            f"{d['opp']}</span>{score}</div>"
            f"<div class='top' style='margin-top:4px'><span style='color:{vc};font-size:1.35rem;font-weight:800'>"
            f"{d['word']} MATCHUP</span><span style='color:{vc};font-size:1.35rem;font-weight:800'>"
            f"{d['overall']:.0f}/100</span></div>"
            f"<div class='mu'>How easy {d['opp']}'s defense is on {d['pos']}s this season (0 = toughest, 100 = easiest)</div>"]
    take = V.matchup_takeaway(d, focus)
    if take:
        html.append(f"<div style='margin:8px 0 4px;font-size:.92rem'>{take}</div>")
    for r in d["stats"]:
        lab = V.SHORT.get(r["stat"], r["stat"].upper())
        bar, note = "", ""
        if r["soft"] is not None:
            t = r["soft"] / 100
            bar = (f"<div style='height:9px;border-radius:5px;background:rgba(128,128,128,.25)'>"
                   f"<div style='height:9px;border-radius:5px;width:{max(t * 100, 4):.0f}%;background:{_grad(t)}'>"
                   "</div></div>")
            tough = r["n"] + 1 - r["rank"]
            note = (("toughest" if tough == 1 else f"{V.ordinal(tough)} toughest") if tough <= r["n"] / 2 else
                    ("easiest" if r["rank"] == 1 else f"{V.ordinal(r['rank'])} easiest")) + f" vs {d['pos']}s"
        if r["expected"] is not None:
            diff = r["actual"] - r["expected"]
            big = max(1.0, 0.15 * r["expected"])
            col = "#1fb866" if diff >= big * 0.5 else "#e8475b" if diff <= -big * 0.5 else "inherit"
            sym = "▲" if diff >= big * 0.5 else "▼" if diff <= -big * 0.5 else "●"
            got = f"<span style='color:{col};font-weight:700'>{sym} {r['actual']:g} / {r['expected']:.1f}</span>"
        else:
            got = f"<b>{r['actual']:g}</b>"
        bold = "color:#3CC8FF;" if r["stat"] == focus else ""
        html.append(f"<div style='margin-top:9px'><div class='top'><span style='{bold}font-weight:700'>{lab}</span>"
                    f"{got}</div>{bar}<div class='mu' style='font-size:.75rem'>{note}</div></div>")
    html.append("<div class='mu' style='font-size:.75rem;margin-top:6px'>▲ beat expected · ▼ fell short · "
                "expected = his season average adjusted for that defense</div>")
    facts = []
    if d.get("min_avg"):
        facts.append(("Minutes", f"{d['min']:.0f} (avg {d['min_avg']:.0f})"))
    if d.get("fga_avg"):
        facts.append(("Shots", f"{d['fga']:.0f} FGA, {d['fta']:.0f} FTA (avg {d['fga_avg']:.0f} FGA)"))
    if d.get("poss") and d.get("lg_poss"):
        pr = d["poss"] / d["lg_poss"] - 1
        facts.append(("Pace", f"{d['poss']:.0f} poss ({pr:+.0%} vs league)"
                      + (" - fast" if pr >= 0.03 else " - slow" if pr <= -0.03 else "")))
    if sc:
        facts.append(("Score", f"{'Won' if sc['result'] == 'W' else 'Lost'} by {abs(sc['margin'])}"
                      + (" - blowout" if abs(sc["margin"]) >= 18 else " - close" if abs(sc["margin"]) <= 6 else "")))
    if d.get("rest") is not None:
        facts.append(("His rest", "BACK-TO-BACK" if d["rest"] == 0 else f"{d['rest']} day(s) off"))
    if d.get("opp_rest") is not None:
        facts.append((f"{d['opp']} rest", "back-to-back" if d["opp_rest"] == 0 else f"{d['opp_rest']} day(s) off"))
    facts.append((f"{d['team']} missing", ", ".join(d["mates_out"]) or "nobody"))
    facts.append((f"{d['opp']} missing", ", ".join(d["opp_out"]) or "nobody"))
    html.append("<div style='margin-top:10px'>" + "".join(
        f"<div class='top' style='font-size:.85rem'><span class='mu'>{a}</span><span>{b}</span></div>"
        for a, b in facts) + "</div></div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def tonight_opp(team: str) -> str:
    try:
        games, _ = core.schedule(day)
    except Exception:  # noqa: BLE001
        return ""
    for g in games.itertuples():
        if g.away == team:
            return g.home
        if g.home == team:
            return g.away
    return ""


with tabs[2]:
    names = sorted(core.player_names())
    jump = st.session_state.pop("goto_lookup", None)          # sent from 🏟 Games
    if jump and jump[0] in names:
        st.session_state["lk_player"] = jump[0]
        st.session_state["lk_opp"] = jump[1]
        st.info(f"Opened from the game sim: {jump[0]} vs {jump[1]}")
    player = st.selectbox("Player", names, index=None, placeholder="Type a name...", key="lk_player")
    if player:
        team = core.player_team(player)
        teams = sorted(core.model.directory["team"].dropna().unique())
        opp_guess = tonight_opp(team)
        if st.session_state.get("lk_opp") not in teams or st.session_state.get("_lk_last") != player:
            if not (jump and jump[0] == player):
                st.session_state["lk_opp"] = opp_guess if opp_guess in teams else teams[0]
        st.session_state["_lk_last"] = player
        c1, c2 = st.columns(2)
        opp = c1.selectbox("Opponent", teams, key="lk_opp")
        period = c2.radio("Period", ["Full game", "1st quarter"], horizontal=True)
        c3, c4 = st.columns(2)
        stat = c3.selectbox("Stat for the line", STAT_KEYS, format_func=stat_name)
        line_txt = c4.text_input("Line (optional)", "")
        try:
            line = float(line_txt) if line_txt.strip() else None
        except ValueError:
            line, _ = None, st.warning("Line must be a number like 24.5")
        if not opp_guess:
            st.caption(f"{team} isn't on the {day:%b %d} slate - pick the opponent.")
        per_key = "q1" if period == "1st quarter" else "full"
        try:
            txt = core.lookup(player, opp, line, period=per_key, line_stat=stat, day=day)
        except Exception as e:  # noqa: BLE001
            txt = None
            st.warning(str(e))
        if txt:
            from q1model import charts
            try:
                rows = core.visual_rows(player, opp, per_key, line, stat, day=day)
                st.pyplot(charts.prop_card(rows, f"{player} vs {opp} · {period.lower()}"), use_container_width=True)
            except Exception as e:  # noqa: BLE001
                st.caption(f"Chart unavailable: {e}")
            # ---- tap a game: how tough was that matchup?
            try:
                from q1model import view as V
                pv = V.player_view(core, player, opp, day, period=per_key)
                lg = pv["log"].head(20)
                st.markdown(f"**Last {len(lg)} games** — tap a game to see how tough that matchup was")
                show = pd.DataFrame({"Date": lg["game_date"].dt.strftime("%b %d"),
                                     "Opp": [("vs " if h else "@ ") + o for h, o in zip(lg["home"], lg["opp"])],
                                     stat_name(stat): lg[stat] if stat in lg else None,
                                     "Min": lg["min"].round(0).astype(int)})
                if line is not None and stat in lg:
                    show["Line"] = ["✅ over" if x > line else "❌ under" if x < line else "push" for x in lg[stat]]
                ev = st.dataframe(show, hide_index=True, use_container_width=True, height=280,
                                  on_select="rerun", selection_mode="single-row", key=f"lk_games_{player}_{opp}")
                rows_sel = list(getattr(getattr(ev, "selection", None), "rows", []) or []) if ev is not None else []
                if rows_sel:
                    gid = lg.iloc[rows_sel[0]]["game_id"]
                    game_matchup_card(V.game_matchup(core, pv, gid), stat)
            except Exception as e:  # noqa: BLE001
                st.caption(f"Game list unavailable: {e}")
            td = core.tendency(player, opp)
            if td is not None and td.games:
                for note, tone in td.notes:
                    color = {"good": "#1fb866", "bad": "#e8475b"}.get(tone)
                    icon = {"good": "▲", "bad": "▼"}.get(tone, "•")
                    st.markdown(f"<div style='color:{color or 'inherit'};font-size:.9rem'>{icon} {note}</div>",
                                unsafe_allow_html=True)
                st.pyplot(charts.shot_chart(td), use_container_width=True)
                st.pyplot(charts.tendency_bars(td), use_container_width=True)
            else:
                st.caption("Shot charts appear after the first play-by-play download (daily update).")
            with st.expander("📝 Full write-up (projections, last 10 games, commentary)"):
                st.code(txt, language=None)


# ------------------------------------------------------------------ 📈 best spots
@st.cache_data(ttl=1800, show_spinner="Ranking tonight...")
def spots(day_s: str, stamp: float, _bucket: int):
    return core.best_spots_all(day_s)


with tabs[3]:
    try:
        bs, msg = spots(str(day), _data_stamp(), int(datetime.now().timestamp() // 1800))
    except Exception as e:  # noqa: BLE001
        bs, msg = pd.DataFrame(), str(e)
    st.caption(msg)
    if len(bs):
        c1, c2 = st.columns(2)
        per = c1.radio("Period", ["Full game", "1st quarter"], horizontal=True, key="bs_per")
        cats = ["All"] + sorted(bs["category"].dropna().unique())
        cat = c2.selectbox("Category", cats)
        view = bs[bs["period"] == ("q1" if per == "1st quarter" else "full")]
        if cat != "All":
            view = view[view["category"] == cat]
        view = view.assign(Stat=view["stat"].map(stat_name))
        st.dataframe(view[["rating", "player", "team", "opp", "Stat", "proj", "season", "tier", "why"]]
                     .rename(columns={"rating": "Rating", "player": "Player", "team": "Team", "opp": "Opp",
                                      "proj": "Proj", "season": "Avg", "tier": "Tier", "why": "Why"}),
                     hide_index=True, use_container_width=True, height=520,
                     column_config={"Rating": st.column_config.NumberColumn(format="%.2f"),
                                    "Proj": st.column_config.NumberColumn(format="%.1f"),
                                    "Avg": st.column_config.NumberColumn(format="%.1f")})


# ------------------------------------------------------------------ 🎲 parlay
with tabs[4]:
    st.session_state.setdefault("legs", [])
    pasted = st.text_area("Paste your legs (one per line)", height=110,
                          placeholder="Buddy Hield Over 13.5 Points\nKeyonte George 30 PA over\nKnicks ML")
    c1, c2 = st.columns(2)
    if c1.button("📋 Read & add legs", use_container_width=True) and pasted.strip():
        try:
            res = core.parse_legs(pasted, day)
            st.session_state["legs"] += res["legs"]
            if res.get("odds"):
                st.session_state["odds"] = str(res["odds"])
            for p in res.get("problems", []):
                st.warning(p)
        except Exception as e:  # noqa: BLE001
            st.warning(str(e))
    if c2.button("🗑 Clear legs", use_container_width=True):
        st.session_state["legs"] = []

    legs = st.session_state["legs"]
    if legs:
        st.caption("Edit any leg right in the table (side, line, stat, period). Untick 'Keep' to remove one.")
        df = pd.DataFrame([dict(Keep=True, Type=l["type"], Who=l.get("player") or l.get("team", ""),
                                Stat=l.get("stat", ""), Period=l.get("period", ""),
                                Side=l.get("side", ""), Line=l.get("line")) for l in legs])
        ed = st.data_editor(
            df, hide_index=True, use_container_width=True, key="legs_editor",
            column_config={
                "Keep": st.column_config.CheckboxColumn(width="small"),
                "Type": st.column_config.TextColumn(disabled=True),
                "Stat": st.column_config.SelectboxColumn(options=[""] + STAT_KEYS),
                "Period": st.column_config.SelectboxColumn(options=["", "full", "q1"]),
                "Side": st.column_config.SelectboxColumn(options=["", "over", "under"]),
                "Line": st.column_config.NumberColumn(step=0.5)})
        new_legs = []
        for (_, row), old in zip(ed.iterrows(), legs):
            if not row["Keep"]:
                continue
            leg = dict(old)
            if leg["type"] == "prop":
                leg.update(player=row["Who"], stat=row["Stat"] or leg["stat"], period=row["Period"] or "full",
                           side=row["Side"] or "over", line=float(row["Line"]) if pd.notna(row["Line"]) else 0.5)
            elif leg["type"] in ("spread", "total"):
                leg.update(team=row["Who"], line=float(row["Line"]) if pd.notna(row["Line"]) else leg.get("line"))
                if leg["type"] == "total":
                    leg["side"] = row["Side"] or leg.get("side", "over")
            else:
                leg.update(team=row["Who"])
            new_legs.append(leg)

        c1, c2 = st.columns(2)
        odds = c1.text_input("Book's parlay odds (optional)", st.session_state.get("odds", ""),
                             placeholder="+600 or 6x")
        n = c2.select_slider("Simulations", [1000, 10000, 25000], value=10000)
        if st.button("🎲 Simulate parlay", type="primary", use_container_width=True):
            try:
                with st.spinner("Simulating..."):
                    r = core.simulate_parlay(new_legs, day, n, odds.strip() or None)
                pc = "#1fb866" if r.get("ev", 0) > 0.03 else "#e8475b" if r.get("ev", 0) < -0.03 else "#9aa4c2"
                st.markdown(f"<h3 style='color:{pc}'>Hit {r['hits']:,} of {r['sims']:,} times · {r['prob']:.1%}</h3>",
                            unsafe_allow_html=True)
                st.caption(f"±{r['moe']:.1%} · fair odds {r['fair_odds']} · if the legs were unrelated: "
                           f"{r['independent_prob']:.1%}")
                if "ev" in r:
                    verdict = ("positive expected value ✅" if r["ev"] > 0.03 else
                               "about break-even" if r["ev"] > -0.03 else "negative expected value ❌")
                    st.markdown(f"Book odds imply **{r['book_implied']:.1%}** → EV **{r['ev']:+.1%}** per $1 "
                                f"({verdict})")
                for l in r["legs"]:
                    col = "#1fb866" if l["prob"] >= 0.55 else "#e8475b" if l["prob"] < 0.45 else "#9aa4c2"
                    st.markdown(f"<div class='pk'><div class='top'><span>{l['leg']}</span>"
                                f"<span style='color:{col}'>{l['prob']:.0%}</span></div>"
                                f"<div style='background:#263056;border-radius:6px;height:8px'>"
                                f"<div style='width:{l['prob'] * 100:.0f}%;background:{col};height:8px;border-radius:6px'>"
                                f"</div></div><div class='mu'>hit {l['hits']:,} times · fair odds {l['fair']}</div></div>",
                                unsafe_allow_html=True)
            except Exception as e:  # noqa: BLE001
                st.warning(str(e))
        with st.expander("🔍 Look up a leg's player"):
            props = [l for l in new_legs if l["type"] == "prop"]
            if props:
                pick = st.selectbox("Leg", range(len(props)),
                                    format_func=lambda i: f"{props[i]['player']} {props[i]['side']} "
                                                          f"{props[i]['line']:g} {stat_name(props[i]['stat'])}")
                l = props[pick]
                opp = tonight_opp(core.player_team(l["player"]))
                if opp:
                    st.code(core.lookup(l["player"], opp, l["line"], period=l["period"], line_stat=l["stat"],
                                        day=day), language=None)
                else:
                    st.caption("His team isn't on this date's slate.")
    else:
        st.caption("No legs yet - paste some above, or add picks from the ★ Picks tab.")


# ------------------------------------------------------------------ 🏟 games
@st.cache_data(ttl=1800, show_spinner="Simulating tonight's games...")
def game_sims(day_s: str, stamp: float, _bucket: int):
    return core.simulate_games(day_s, 1000)


with tabs[5]:
    try:
        g, msg = game_sims(str(day), _data_stamp(), int(datetime.now().timestamp() // 1800))
    except Exception as e:  # noqa: BLE001
        g, msg = pd.DataFrame(), str(e)
    st.caption(msg)
    for r in g.itertuples() if len(g) else []:
        fav = r.home if r.home_win >= r.away_win else r.away
        st.markdown(
            f"<div class='pk'><div class='top'><span>{r.away} @ {r.home}</span><span class='mu'>{r.tip}</span></div>"
            f"<div>{r.away} {r.away_win:.0%} ({r.away_fair}) · {r.home} {r.home_win:.0%} ({r.home_fair})</div>"
            f"<div class='mu'>Proj {r.away_score:.0f}-{r.home_score:.0f} · {fav} favored · spread "
            f"{r.home} {r.home_spread:+.1f} · total {r.total:.1f}"
            + (f" · out: {r.away_out} / {r.home_out}" if (r.away_out or r.home_out) else "")
            + "</div></div>", unsafe_allow_html=True)
        with st.expander(f"🔎 {r.away} @ {r.home} — full breakdown"):
            if st.button("Simulate this game in detail (2,000 sims)", key=f"gb_{r.away}_{r.home}",
                         use_container_width=True):
                st.session_state[f"gb_{r.away}_{r.home}"] = core.game_breakdown(r.away, r.home, day, 2000)
            gb = st.session_state.get(f"gb_{r.away}_{r.home}")
            if gb:
                res = gb["result"]
                c1, c2, c3 = st.columns(3)
                c1.metric(f"{res['away']} win", f"{res['p_away']:.0%}", res["fair_away"])
                c2.metric("Typical score", f"{res['away_med']:.0f}-{res['home_med']:.0f}",
                          f"total {res['total']:.0f}", delta_color="off")
                c3.metric(f"{res['home']} win", f"{res['p_home']:.0%}", res["fair_home"])
                st.caption(f"Close (≤5): {res['close']:.0%} · Blowouts (15+): {res['blowout']:.0%} · "
                           f"Overtime: {res['ot']:.0%}")
                st.markdown("**What happened**")
                for txt, tone in gb["story"]:
                    col = {"good": "#1fb866", "bad": "#e8475b"}.get(tone, "inherit")
                    st.markdown(f"<div style='color:{col};font-size:.88rem'>{'▲' if tone == 'good' else '▼' if tone == 'bad' else '•'} {txt}</div>",
                                unsafe_allow_html=True)
                st.markdown("**Simulated box score**")
                pl = gb["players"].rename(columns={"player": "Player", "team": "Team", "pos": "Pos", "min": "Min",
                                                   "pts": "PTS", "reb": "REB", "ast": "AST", "fg3m": "3PM",
                                                   "swing": "Win swing", "matchup": "Matchup"})
                st.caption("Tap a player to open his 🔍 Lookup.")
                ev = st.dataframe(pl[["Team", "Player", "Pos", "Min", "PTS", "REB", "AST", "3PM", "Win swing", "Matchup"]]
                                  .round(1), hide_index=True, use_container_width=True,
                                  on_select="rerun", selection_mode="single-row", key=f"gbp_{r.away}_{r.home}")
                rows_sel = list(getattr(getattr(ev, "selection", None), "rows", []) or []) if ev is not None else []
                if rows_sel:
                    who = pl.iloc[rows_sel[0]]
                    vs = r.home if who["Team"] == r.away else r.away
                    mark = (r.away, r.home, int(rows_sel[0]))
                    if st.session_state.get("_gb_jump") != mark:      # new tap: load Lookup and rerun once
                        st.session_state["_gb_jump"] = mark
                        st.session_state["goto_lookup"] = (who["Player"], vs)
                        st.rerun()
                    st.success(f"{who['Player']} vs {vs} is loaded in 🔍 Lookup.")
                    if st.session_state.get("_gb_tabbed") != mark:
                        st.session_state["_gb_tabbed"] = mark
                        switch_tab(2)
                st.markdown("**Team vs team** (rank of 30, #1 = best)")
                st.dataframe(pd.DataFrame([{"Stat": t["label"],
                                            res["away"]: f"{t['away']:.1f} (#{t['away_rank']})",
                                            res["home"]: f"{t['home']:.1f} (#{t['home_rank']})",
                                            "Edge": t["edge"] or "-"} for t in gb["teams"]]),
                             hide_index=True, use_container_width=True)
                st.markdown("**Home vs road**")
                st.dataframe(pd.DataFrame([{"Team": t, "Home": f"{s['home']['wins']}-{s['home']['games'] - s['home']['wins']}"
                                            f" ({s['home']['scored']:.0f}-{s['home']['allowed']:.0f})",
                                            "Road": f"{s['road']['wins']}-{s['road']['games'] - s['road']['wins']}"
                                            f" ({s['road']['scored']:.0f}-{s['road']['allowed']:.0f})"}
                                           for t, s in gb["splits"].items()]), hide_index=True, use_container_width=True)
                if gb["psplits"]:
                    st.dataframe(pd.DataFrame([{"Player": x["player"], "Tonight": x["tonight"],
                                                "PTS home/road": f"{x['home_pts']:.1f} / {x['road_pts']:.1f}",
                                                "REB home/road": f"{x['home_reb']:.1f} / {x['road_reb']:.1f}",
                                                "AST home/road": f"{x['home_ast']:.1f} / {x['road_ast']:.1f}"}
                                               for x in gb["psplits"]]), hide_index=True, use_container_width=True)


# ------------------------------------------------------------------ 📊 results (machine learning)
@st.cache_data(ttl=3600, show_spinner=False)
def ml_results(stamp: float):
    from q1model import learn
    return learn.results(DATA)


with tabs[6]:
    res = ml_results(_data_stamp())
    info = res.get("calibrator", {}) if res else {}
    if not res or "fav_total" not in res:
        st.info("No graded picks yet. Every morning the app saves the day's picks and grades them once the "
                "box scores are in - results show up here after the first update.")
    else:
        fav = res["fav_total"]
        st.markdown(f"**Learning:** {info.get('note', '')}  \n"
                    f"<span class='mu'>{info.get('n_rows', 0):,} graded player-stats over {info.get('n_days', 0)} "
                    f"days · last trained {info.get('trained', '-')}</span>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Favorite picks", f"{len(fav)}", f"{fav['fav_hit'].mean():.0%} hit")
        for col, side in ((c2, "over"), (c3, "under")):
            s = fav[fav["fav_side"] == side]
            if len(s):
                col.metric(side.title() + "s", f"{int(s['fav_hit'].sum())}-{int(len(s) - s['fav_hit'].sum())}",
                           f"{s['fav_hit'].mean():.0%}")
        st.caption("Graded against each pick's own line. Includes back-tested days (the model rebuilt each day "
                   "using only earlier games) plus every live day since tracking started.")
        st.markdown("**By stat**")
        bs = res["by_stat"].assign(stat=lambda d: d["stat"].map(stat_name),
                                   **{"hit %": lambda d: (d["mean"] * 100).round(0)})
        st.dataframe(bs.rename(columns={"fav_side": "side", "count": "picks"})[["side", "stat", "picks", "hit %"]],
                     hide_index=True, use_container_width=True)
        st.markdown("**Did the hit chances come true?**")
        fc = res["fav_calib"].assign(range=lambda d: d["fav_chance"].astype(str),
                                     said=lambda d: (d["said"] * 100).round(0),
                                     hit=lambda d: (d["hit"] * 100).round(0))
        st.dataframe(fc[["range", "picks", "said", "hit"]].rename(
            columns={"range": "model said", "said": "avg said %", "hit": "actually hit %"}),
            hide_index=True, use_container_width=True)
        st.caption("If 'actually hit' runs below 'said', the raw model is overconfident - that's exactly what "
                   "the learner corrects once it switches on.")
        last = res["by_day"].sort_values("date", ascending=False).head(14)
        st.markdown("**Recent days**")
        st.dataframe(last.assign(hit=lambda d: (d["mean"] * 100).round(0)).rename(
            columns={"fav_side": "side", "count": "picks", "hit": "hit %"})[["date", "side", "picks", "hit %"]],
            hide_index=True, use_container_width=True)
        if info.get("weights"):
            with st.expander("What the learner found (factor weights)"):
                names = {"lp": "Model's own hit chance", "lmf": "Matchup", "lsim": "Vs similar teams",
                         "lb2b": "His back-to-back history", "lform": "Last-10 form", "linj": "Teammates out",
                         "minz": "Projected minutes", "ltend": "Shot/assist/rebound tendencies"}
                w = pd.DataFrame([(names[k], v) for k, v in info["weights"].items() if k in names],
                                 columns=["factor", "weight"])
                st.dataframe(w, hide_index=True, use_container_width=True)
                st.caption("Positive = the factor really does push results toward the over. Near 0 = it hasn't "
                           "mattered. Negative = it's been misleading and the learner now leans against it.")


# ------------------------------------------------------------------ 🩹 injuries
with tabs[7]:
    if st.button("🔄 Refresh injuries now"):
        st.info(core.refresh_injuries())
        st.cache_data.clear()
    inj = core.injury_table()
    if len(inj):
        teams = ["All"] + sorted(inj["team"].dropna().unique())
        t = st.selectbox("Team", teams)
        st.dataframe(inj if t == "All" else inj[inj["team"] == t], hide_index=True, use_container_width=True)

st.caption("For entertainment and research. Bet responsibly.")
