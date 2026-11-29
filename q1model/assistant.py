"""🤖 Ask AI: a free AI assistant that runs on your own computer (Ollama), wired into the model.

The AI never guesses numbers: when you ask about a player, a parlay, tonight's picks or how the
model has been doing, it calls the model's own tools (lookup, parlay simulator, favorite picks,
best spots, game sims, machine-learning track record, injuries) and explains the results.

Setup (one time, free): install Ollama from ollama.com, then in a terminal run
    ollama pull qwen2.5:7b
Ollama keeps running in the background; the app talks to it at http://localhost:11434.
"""
from __future__ import annotations

import json
from datetime import date

import pandas as pd

DEFAULT_MODEL = "qwen2.5:7b"
HOST = "http://localhost:11434"
MAX_TOOL_ROUNDS = 6
MAX_TOOL_CHARS = 6000

SYSTEM = """You are the betting-analysis assistant inside Hamza's NBA props model (full-game and
1st-quarter player props, parlays, moneylines). Today's slate date is {day}.

Rules:
- NEVER invent stats, lines, odds or probabilities. Get every number from a tool, then explain it.
  Copy numbers exactly as the tool gives them. Each tool result has a VERDICT line - use it.
- Never say "let's use a function" - just call the tool.
- Below 50% means the bet is MORE LIKELY TO LOSE. Never call a chance under 50% "high" or "good".
- When the user tells you news (a player is out / back, someone is starting or playing point guard):
  1) call set_injury or set_position so the model uses it, 2) call teammate_split to see how the player
  actually did when that teammate sat, 3) then call compare_props. Weigh the split against the model:
  say what each says and give your overall lean, noting small samples (under 5 games).
- When the user gives two or more props/lines and asks which is more likely or which line is better,
  call compare_props with every option (one per line, add each option's odds after it if known,
  e.g. "Cade Over 24.5 Points -110"). Rank them, say which has the higher chance and WHY
  (projection vs line, minutes, matchup rank, form, injuries), and which is the best value at its odds.
- For a parlay the user pastes or describes, call simulate_parlay with the legs one per line
  (e.g. "Cade Cunningham Under 8.5 Assists"). Include the book odds if given.
- For "is X a good bet" or a player question, call lookup_player.
- For "why / how does he score, get assists, get rebounds, shot chart, how do they guard him", call
  tendencies. Lines marked GOOD are favorable for the over, BAD are tough.
- For "what should I bet / best picks tonight", call favorite_picks (and best_spots if useful).
- For "how accurate is the model / machine learning / track record", call model_track_record.
- Be direct and concise (short paragraphs or bullets). Give the hit chance, fair odds and
  whether the price is +EV when odds are known. Mention big injury news from the tools.
- A positive-EV bet can still lose; don't promise wins. If the user seems to be chasing losses
  or betting more than they can afford, gently say so.
"""

TOOLS = [
    {"type": "function", "function": {
        "name": "lookup_player",
        "description": "Full model write-up for one player tonight: projections for every stat, matchup "
                       "ranks, injuries, commentary, last 10 games, and hit chance for a line if given.",
        "parameters": {"type": "object", "properties": {
            "player": {"type": "string", "description": "Player name, e.g. 'Cade Cunningham'"},
            "stat": {"type": "string", "description": "pts, reb, ast, fg3m, stl, blk, pra, pr, pa, ra (optional)"},
            "line": {"type": "number", "description": "Prop line, e.g. 24.5 (optional)"},
            "period": {"type": "string", "enum": ["full", "q1"], "description": "full game (default) or 1st quarter"},
            "opponent": {"type": "string", "description": "Team abbreviation; leave empty to use tonight's opponent"}},
            "required": ["player"]}}},
    {"type": "function", "function": {
        "name": "compare_props",
        "description": "Compare several separate props or alternate lines (NOT as a parlay): each one's chance "
                       "of hitting, fair odds, value vs its odds, and the reasons (projection, minutes, matchup, "
                       "form, injuries). Use for 'which is more likely' / 'which line is better'.",
        "parameters": {"type": "object", "properties": {
            "props": {"type": "string", "description": "One prop per line, optional odds at the end, e.g. "
                                                       "'Cade Cunningham Over 24.5 Points -110\nCade Cunningham "
                                                       "Over 8.5 Assists +105\nJalen Duren 10+ Rebounds'"}},
            "required": ["props"]}}},
    {"type": "function", "function": {
        "name": "simulate_parlay",
        "description": "Simulate a parlay 10,000 times with the model (same-game legs simulated together). "
                       "Returns how often each leg and the whole parlay hit, fair odds and EV vs the book odds.",
        "parameters": {"type": "object", "properties": {
            "legs": {"type": "string", "description": "One leg per line, e.g. 'Trae Young Over 11.5 Points\\n"
                                                      "Celtics ML\\nJamal Murray 5+ Assists'"},
            "odds": {"type": "string", "description": "Book's parlay odds like '+350' or '-120' (optional)"}},
            "required": ["legs"]}}},
    {"type": "function", "function": {
        "name": "teammate_split",
        "description": "How a player has actually played with vs without a teammate this season (games, "
                       "minutes, points, rebounds, assists, threes, PRA, PA), plus how often he cleared a line.",
        "parameters": {"type": "object", "properties": {
            "player": {"type": "string"}, "teammate": {"type": "string"},
            "stat": {"type": "string", "description": "pts, reb, ast, fg3m, pra, pa, pr, ra (optional)"},
            "line": {"type": "number", "description": "optional line to count overs"}},
            "required": ["player", "teammate"]}}},
    {"type": "function", "function": {
        "name": "set_injury",
        "description": "Tell the model a player's status tonight (OUT, DOUBTFUL, QUESTIONABLE, or ACTIVE to clear). "
                       "Projections then move that player's minutes/usage to teammates.",
        "parameters": {"type": "object", "properties": {
            "player": {"type": "string"},
            "status": {"type": "string", "enum": ["OUT", "DOUBTFUL", "QUESTIONABLE", "ACTIVE"]}},
            "required": ["player", "status"]}}},
    {"type": "function", "function": {
        "name": "set_position",
        "description": "Change the position the model uses for a player (PG, SG, SF, PF, C), e.g. when he's now "
                       "running point. Matchup ranks are by position, so this changes the matchup.",
        "parameters": {"type": "object", "properties": {
            "player": {"type": "string"}, "pos": {"type": "string", "enum": ["PG", "SG", "SF", "PF", "C"]}},
            "required": ["player", "pos"]}}},
    {"type": "function", "function": {
        "name": "tendencies",
        "description": "A player's shot zones, play types, where his assists and rebounds come from, and how "
                       "tonight's opponent defends each of those (ranks, green/red verdicts, matchup factors).",
        "parameters": {"type": "object", "properties": {
            "player": {"type": "string"},
            "opponent": {"type": "string", "description": "Team abbreviation; empty = tonight's opponent"}},
            "required": ["player"]}}},
    {"type": "function", "function": {
        "name": "favorite_picks",
        "description": "Tonight's Favorite Picks: the model's 7-10 best overs and 7-10 best unders with "
                       "lines, hit chances (machine-learning adjusted when available) and reasons.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "best_spots",
        "description": "Tonight's most favorable (or toughest) player-stat spots ranked by rating.",
        "parameters": {"type": "object", "properties": {
            "period": {"type": "string", "enum": ["full", "q1"]},
            "stat": {"type": "string", "description": "Optional filter: pts, reb, ast, fg3m, stl, blk, pra"},
            "worst": {"type": "boolean", "description": "true = toughest spots (for unders)"}}}}},
    {"type": "function", "function": {
        "name": "game_sims",
        "description": "Moneyline simulations for tonight's games: win chances, fair odds, projected score, "
                       "spread and total.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "model_track_record",
        "description": "Machine-learning track record: how Favorite Picks have actually hit (overall, overs, "
                       "unders, by stat, recent days), whether hit chances came true, and what the learner "
                       "found about each factor.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "injuries",
        "description": "Current injury report, optionally for one team.",
        "parameters": {"type": "object", "properties": {
            "team": {"type": "string", "description": "Team abbreviation, e.g. DET (optional)"}}}}},
]


class Assistant:
    def __init__(self, core, model: str = DEFAULT_MODEL, host: str = HOST):
        self.core, self.model, self.host = core, model, host.rstrip("/")
        self.day = date.today()
        self.history: list[dict] = []
        self.facts: list[str] = []

    # ---------------------------------------------------------------- Ollama
    def _post(self, path: str, body: dict | None = None, timeout: int = 300) -> dict:
        import urllib.request
        req = urllib.request.Request(self.host + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())

    def status(self) -> tuple[bool, str]:
        try:
            tags = self._post("/api/tags", None, timeout=5)
        except Exception:  # noqa: BLE001
            return False, ("The AI isn't running. Install Ollama (free) from ollama.com, open it, then run "
                           f"'ollama pull {self.model}' once in a terminal.")
        names = [m.get("name", "") for m in tags.get("models", [])]
        if not any(n == self.model or n.split(":")[0] == self.model.split(":")[0] and ":" not in self.model
                   or n == self.model + ":latest" for n in names):
            return False, (f"Ollama is running but the model '{self.model}' isn't downloaded. In a terminal run: "
                           f"ollama pull {self.model}")
        return True, f"AI ready ({self.model}, running free on this computer)."

    def reset(self):
        self.history = []

    def ask(self, text: str, day=None, progress=None) -> str:
        if day is not None:
            self.day = pd.Timestamp(day).date()
        if not self.history:
            self.history.append({"role": "system", "content": SYSTEM.format(day=self.day.strftime("%A %b %d, %Y"))})
        self.history.append({"role": "user", "content": text})
        self.facts = []
        nudged = False
        for _ in range(MAX_TOOL_ROUNDS + 2):
            res = self._post("/api/chat", {"model": self.model, "messages": self.history, "tools": TOOLS,
                                           "stream": False, "options": {"temperature": 0.1}})
            msg = res.get("message", {})
            self.history.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
            calls = msg.get("tool_calls") or []
            if not calls:
                content = (msg.get("content") or "").strip()
                described = any(t["function"]["name"] in content for t in TOOLS) or "function" in content.lower()
                if described and not nudged:          # it talked about a tool instead of calling it
                    nudged = True
                    self.history.append({"role": "user", "content": "Call the tool now (don't describe it), "
                                                                    "then answer with its numbers."})
                    continue
                return content or "(no answer)"
            for call in calls:
                fn = call.get("function", {})
                name, args = fn.get("name", ""), fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                if progress:
                    progress(f"🔧 {name.replace('_', ' ')}...")
                out = self.run_tool(name, args)
                self.facts += [ln for ln in out.splitlines() if ln.startswith(("VERDICT", "SPLIT", "SET"))]
                self.history.append({"role": "tool", "content": out[:MAX_TOOL_CHARS], "tool_name": name})
        return "I couldn't finish that - try asking a bit more specifically."

    # ---------------------------------------------------------------- tools
    def run_tool(self, name: str, a: dict) -> str:
        try:
            fn = getattr(self, "_t_" + name)
        except AttributeError:
            return f"Unknown tool {name}."
        try:
            return fn(**{k: v for k, v in a.items() if v not in (None, "")})
        except Exception as e:  # noqa: BLE001 - the AI reads the error and can try again
            return f"Tool error: {e}"

    def _name(self, player: str) -> str:
        """Exact name, or a unique partial / nickname match ('cade', 'sga', 'wemby')."""
        d = self.core.model.directory
        try:
            return d.loc[self.core.model.find_player(player), "player_name"]
        except KeyError:
            pass
        try:
            legs = self.core.parse_legs(f"{player} over 0.5 points", self.day)["legs"]
            if legs:
                return legs[0]["player"]
        except Exception:  # noqa: BLE001
            pass
        q = str(player).lower().strip()
        hits = [n for n in d["player_name"] if q in n.lower()]
        if len(hits) == 1:
            return hits[0]
        raise KeyError(f"no single player matches '{player}'" + (f" (could be: {', '.join(hits[:5])})" if hits else ""))

    def _opp(self, team: str) -> str:
        games, _ = self.core.schedule(self.day)
        for g in games.itertuples():
            if g.away == team:
                return g.home
            if g.home == team:
                return g.away
        return ""

    def _t_lookup_player(self, player, stat="pts", line=None, period="full", opponent=None):
        name = self._name(player)
        opp = opponent or self._opp(self.core.player_team(name))
        if not opp:
            return f"{name}'s team ({self.core.player_team(name)}) doesn't play on {self.day:%b %d}."
        return self.core.lookup(name, opp, float(line) if line is not None else None,
                                period="q1" if str(period).lower().startswith("q") else "full",
                                line_stat=str(stat).lower(), day=self.day)

    def _t_compare_props(self, props):
        import re
        from .sim import implied
        out = []
        for raw in [x.strip() for x in str(props).splitlines() if x.strip()]:
            m = re.search(r"\s*\(?([+-]\d{3,4})\)?\s*$", raw)
            odds = m.group(1) if m else None
            text = raw[:m.start()] if m else raw
            parsed = self.core.parse_legs(text, self.day)
            if not parsed["legs"]:
                out.append(dict(name=raw, err="couldn't read: " + "; ".join(parsed.get("problems", []))))
                continue
            leg = parsed["legs"][0]
            r = self.core.simulate_parlay([leg], self.day, 10000, None)
            lg = r["legs"][0]
            row = dict(name=lg["leg"], prob=lg["prob"], fair=lg["fair"], odds=odds)
            if odds:
                row["book"] = implied(odds)
                row["ev"] = lg["prob"] / row["book"] - 1
            if leg["type"] == "prop":
                row["why"] = self._why(leg)
            out.append(row)
        ok = sorted([o for o in out if "prob" in o], key=lambda o: -o["prob"])
        lines = ["Ranked by chance of hitting (each bet on its own, 10,000 sims):"]
        for i, o in enumerate(ok, 1):
            val = (f"; at {o['odds']} the book implies {o['book']:.1%} -> EV {o['ev']:+.1%}"
                   if o.get("odds") else "")
            lines.append(f"{i}. {o['name']}: {o['prob']:.1%} (fair odds {o['fair']}{val}). {o.get('why', '')}")
        for o in ok:
            word = ("likely to hit" if o["prob"] >= 0.6 else "slight lean to hit" if o["prob"] >= 0.52 else
                    "coin flip" if o["prob"] >= 0.48 else "more likely to MISS" if o["prob"] >= 0.35 else
                    "unlikely to hit")
            be = f"; break-even at {o['odds']} is {o['book']:.1%} -> {'+EV' if o['ev'] > 0 else 'no value'}" \
                if o.get("odds") else f"; break-even at -110 is 52.4% -> {'+EV' if o['prob'] > 0.524 else 'no value'}"
            lines.append(f"VERDICT {o['name']}: model {o['prob']:.0%} = {word}{be}.")
        if any("ev" in o for o in ok):
            best = max((o for o in ok if "ev" in o), key=lambda o: o["ev"])
            lines.append(f"Best value at the given odds: {best['name']} (EV {best['ev']:+.1%}).")
        lines += [f"- {o['name']}: {o['err']}" for o in out if "err" in o]
        return "\n".join(lines)

    def _why(self, leg) -> str:
        """Short reasons from the model for one prop."""
        try:
            name = self.core.model.directory.loc[self.core.model.find_player(leg["player"]), "player_name"]
            sl, _ = self.core.slate(self.day, leg.get("period", "full"))
            r = sl[sl["player"] == name]
            if r.empty:
                return ""
            r = r.iloc[0]
            st = leg["stat"]
            comps = {"pra": ["pts", "reb", "ast"], "pr": ["pts", "reb"], "pa": ["pts", "ast"],
                     "ra": ["reb", "ast"], "sb": ["stl", "blk"]}.get(st, [st])
            proj = sum(float(r[c]) for c in comps if c in r)
            avg = sum(float(r[f"avg_{c}"]) for c in comps if f"avg_{c}" in r)
            l10 = sum(float(r[f"l10_{c}"]) for c in comps if f"l10_{c}" in r)
            bits = [f"proj {proj:.1f} vs line {leg['line']:g} (season {avg:.1f}, last 10 {l10:.1f})",
                    f"{r['minutes']:.0f} min projected"]
            c0 = comps[0]
            if f"mf_{c0}" in r:
                rk = r.get(f"rank_{c0}")
                bits.append(f"matchup x{float(r[f'mf_{c0}']):.2f}" + (f" (opp #{int(rk)} most allowed to his position)"
                                                                     if pd.notna(rk) else ""))
            if r.get("b2b"):
                bits.append("back-to-back")
            if r.get("teammates_out"):
                bits.append(f"teammates out: {r['teammates_out']}")
            if str(r.get("status", "")) not in ("", "nan"):
                bits.append(f"status {r['status']}")
            return "Why: " + "; ".join(bits) + "."
        except Exception:  # noqa: BLE001
            return ""

    def _t_simulate_parlay(self, legs, odds=None):
        parsed = self.core.parse_legs(str(legs), self.day)
        if not parsed["legs"]:
            return "Couldn't read any legs. Problems: " + "; ".join(parsed.get("problems", []))
        odds = odds or parsed.get("odds")
        r = self.core.simulate_parlay(parsed["legs"], self.day, 10000, str(odds) if odds else None)
        out = [f"Parlay hit {r['hits']:,} of {r['sims']:,} sims = {r['prob']:.1%} (fair odds {r['fair_odds']}; "
               f"if legs were unrelated {r['independent_prob']:.1%})."]
        if "ev" in r:
            out.append(f"Book odds {odds} imply {r['book_implied']:.1%}; EV {r['ev']:+.1%} per $1.")
        out += [f"- {l['leg']}: {l['prob']:.1%} (fair {l['fair']})" for l in r["legs"]]
        if parsed.get("problems"):
            out.append("Couldn't read: " + "; ".join(parsed["problems"]))
        return "\n".join(out)

    def _t_teammate_split(self, player, teammate, stat=None, line=None):
        name, mate = self._name(player), self._name(teammate)
        h = self.core.full_table.copy()
        h["pra"], h["pa"] = h["pts"] + h["reb"] + h["ast"], h["pts"] + h["ast"]
        h["pr"], h["ra"] = h["pts"] + h["reb"], h["reb"] + h["ast"]
        me = h[(h["player_name"] == name) & (h["min"] > 0)]
        team = me["team"].iloc[-1] if len(me) else None
        played = set(h[(h["player_name"] == mate) & (h["min"] > 0)]["game_id"])
        me = me[me["team"] == team]
        out = [f"{name} this season, with vs without {mate}:"]
        for label, g in (("WITH", me[me["game_id"].isin(played)]), ("WITHOUT", me[~me["game_id"].isin(played)])):
            if g.empty:
                out.append(f"SPLIT {label} {mate}: no games.")
                continue
            m = g[["min", "pts", "reb", "ast", "fg3m", "pra", "pa"]].mean()
            txt = (f"SPLIT {label} {mate}: {len(g)} games - {m['min']:.1f} min, {m['pts']:.1f} pts, {m['reb']:.1f} reb, "
                   f"{m['ast']:.1f} ast, {m['fg3m']:.1f} 3PM, PRA {m['pra']:.1f}, PA {m['pa']:.1f}")
            if stat and line is not None and str(stat).lower() in g:
                k = str(stat).lower()
                txt += f"; over {float(line):g} {k} in {int((g[k] > float(line)).sum())} of {len(g)}"
            if label == "WITHOUT":
                txt += " (opponents: " + ", ".join(g.sort_values("game_date")["opp"].tolist()[-8:]) + ")"
            out.append(txt + ".")
        if len(me[~me["game_id"].isin(played)]) < 5:
            out.append("Note: under 5 games without him - a small sample.")
        return "\n".join(out)

    def _t_set_injury(self, player, status):
        name, status = self._name(player), str(status).upper()
        team = self.core.player_team(name)
        if status == "ACTIVE":
            self.core.injuries.remove_manual(name)
        else:
            self.core.injuries.set_manual(name, team, status, "set in Ask AI")
        return f"SET {name} ({team}) = {status} for tonight; projections now account for it."

    def _t_set_position(self, player, pos):
        name = self._name(player)
        self.core.set_position(name, str(pos).upper())
        return f"SET {name} position = {str(pos).upper()} (matchup ranks now use {str(pos).upper()})."

    def _t_tendencies(self, player, opponent=None):
        name = self._name(player)
        opp = opponent or self._opp(self.core.player_team(name))
        if not opp:
            return f"{name}'s team doesn't play on {self.day:%b %d}; give an opponent."
        td = self.core.tendency(name, opp)
        if td is None or not td.games:
            return "No play-by-play downloaded yet - run Update stats."
        tag = {"good": "GOOD", "bad": "BAD", "info": "INFO"}
        lines = [f"{name} vs {opp} tendencies ({td.games} games):"]
        lines += [f"{tag[tone]}: {txt}" for txt, tone in td.notes]
        lines.append("VERDICT tendency matchup factors (1.00 = neutral, above = favorable): "
                     + ", ".join(f"{k} x{v:.2f}" for k, v in td.factors.items()))
        return "\n".join(lines)

    def _t_favorite_picks(self):
        fp, msg = self.core.favorite_picks(self.day)
        if fp.empty:
            return msg
        rows = [f"{'O' if r.side == 'over' else 'U'}{r.rank} {r.player} ({r.team} vs {r.opp}): {r.pick}, "
                f"hit chance {r.chance:.0%}, proj {r.proj:.1f} vs avg {r.season:.1f}. Why: {r.why}"
                for r in fp.itertuples()]
        return msg + "\n" + "\n".join(rows)

    def _t_best_spots(self, period="full", stat=None, worst=False):
        bs, msg = self.core.best_spots_all(self.day)
        if bs.empty:
            return msg
        v = bs[bs["period"] == ("q1" if str(period).startswith("q") else "full")]
        if stat:
            v = v[v["stat"] == str(stat).lower()]
        v = v.sort_values("rating", ascending=bool(worst)).head(12)
        return "\n".join(f"{r.rating:.2f} {r.player} ({r.team} vs {r.opp}) {r.stat}: proj {r.proj:.1f}, "
                         f"avg {r.season:.1f}, {r.tier}. {r.why}" for r in v.itertuples())

    def _t_game_sims(self):
        g, msg = self.core.simulate_games(self.day, 1000)
        if g.empty:
            return msg
        return "\n".join(f"{r.away} @ {r.home}: {r.away} {r.away_win:.0%} ({r.away_fair}), {r.home} {r.home_win:.0%} "
                         f"({r.home_fair}); proj {r.away_score:.0f}-{r.home_score:.0f}, spread {r.home} "
                         f"{r.home_spread:+.1f}, total {r.total:.1f}. Out: {r.away_out or '-'} / {r.home_out or '-'}"
                         for r in g.itertuples())

    def _t_model_track_record(self):
        from . import learn
        res = learn.results(self.core.data_dir)
        if not res or "fav_total" not in res:
            return "No graded picks yet - the track record builds after Update stats runs the learner."
        fav, info = res["fav_total"], res.get("calibrator", {})
        out = [f"Favorite picks graded: {len(fav)}, hit {fav['fav_hit'].mean():.1%}."]
        for _, r in res["by_side"].iterrows():
            out.append(f"{r['fav_side']}s: {int(r['count'])} picks, {r['mean']:.1%} hit")
        out.append("By stat: " + "; ".join(f"{r['fav_side']} {r['stat']} {r['mean']:.0%} ({int(r['count'])})"
                                           for _, r in res["by_stat"].iterrows()))
        out.append("Said vs actually hit: " + "; ".join(f"{r.fav_chance}: said {r.said:.0%}, hit {r.hit:.0%} "
                                                          f"({int(r.picks)})" for r in res["fav_calib"].itertuples()))
        out.append(f"Learner: {info.get('note', '')} Weights (positive = pushes toward overs): {info.get('weights')}")
        return "\n".join(out)

    def _t_injuries(self, team=None):
        inj = self.core.injury_table()
        if team:
            inj = inj[inj["team"].astype(str).str.upper() == str(team).upper()]
        if inj.empty:
            return "No injuries listed."
        cols = [c for c in ("player", "team", "status", "note") if c in inj]
        return "\n".join(" | ".join(str(r[c]) for c in cols) for _, r in inj.head(60).iterrows())
