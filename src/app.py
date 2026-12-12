"""Browser interface for the demo, run locally.

Run: make ui    (or: python -m streamlit run src/app.py)

Built with Streamlit [streamlit] and Altair [vanderplas2018]. Showing a real schedule next to the model's
follows Meier's thesis [meier2025].
"""
import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.data.players import players_in_band
from src.demo import comparison, itinerary, no_route, stored_scores
from src.evaluation.season_2025 import real_score
from src.evaluation.tournament_values import tournament_values
from src.optimization.problem import MAX_CONSECUTIVE_WEEKS, ROOT, favour_surface, load_problem
from src.optimization.solvers import milp
from src.visualization.interactive import MODEL, route_page

PLAN, COMPARE, TRUST = "Plan a season", "Model against reality", "How reliable is it?"
BANDS = ("31-60", "61-100")


def table(p, plan: list, main_label: str = "direct") -> None:
    t = itinerary(p, plan, main_label).astype({"week": str})
    text, config = st.column_config.TextColumn, st.column_config
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "week": text("Week"), "date": text("Date"), "tournament": text("Tournament"), "city": text("City"),
        "category": text("Category", help="GS: Grand Slam, M1000: Masters 1000, 500 and 250: ATP 500 and 250."),
        "entry": text("Entry", help="Direct: accepted by ranking. Qualifying: must win the qualifying rounds first."),
        "points": config.NumberColumn("Expected points", help="Average points players of the same ranking band "
                                      "earned at this kind of event in 2022-2024."),
        "travel_usd": config.NumberColumn("Travel (USD)", format="%.0f",
                                          help="The flight from the previous stop (400 USD + 0.20 USD per km)."),
        "lodging_usd": config.NumberColumn("Lodging (USD)", format="%.0f", help="2,000 USD per tournament week."),
        "via_home": text("Flies home first", help="With three or more free weeks before it, the player goes home.")})
    st.caption("The last row is the flight home. Prices are assumptions, not measured costs.")


def cards(*items) -> None:
    """items: (label, value) or (label, value, keyword arguments of st.metric)."""
    for column, (label, value, *more) in zip(st.columns(len(items)), items):
        column.metric(label, value, border=True, **(more[0] if more else {}))


def draw(*routes) -> None:
    components.html(route_page(*routes), height=480)


def options() -> dict:
    """The scenario settings shared by two views; all off by default."""
    with st.sidebar.expander("Scenario options"):
        masters = st.checkbox("Require the mandatory Masters 1000", help="The plan must include these events.")
        weeks = st.number_input("Most consecutive weeks", 1, 12, MAX_CONSECUTIVE_WEEKS,
                                help="At most this many weeks of play in a row, then one week off.")
        events = st.number_input("Most tournaments", 0, 40, None, placeholder="no limit",
                                 help="An upper limit on how many tournaments the season may have.")
        km = st.number_input("Most kilometres", 0, 500_000, None, step=5_000, placeholder="no limit",
                             help="An upper limit on the distance flown, including trips home.")
        zones = st.number_input("Most time zones back to back", 0, 12, None, placeholder="no limit",
                                help="Jet lag: how many time zones may be crossed between events in consecutive weeks.")
        surface = st.selectbox("Better on surface (assumption)", ["Clay", "Grass", "Hard"], index=None,
                               placeholder="none",
                               help="Assume the player earns more points than the average of their band on this surface. "
                                    "It is your assumption, not an estimate from data.")
        factor = st.slider("Points factor on that surface", 1.0, 2.0, 1.3, 0.1, disabled=surface is None,
                           help="1.3 means 30% more expected points on that surface.")
    limits = {name: value for name, value in (("max_events", events), ("max_km", km), ("max_zones", zones))
              if value is not None}
    if weeks != MAX_CONSECUTIVE_WEEKS:
        limits["max_weeks"] = weeks
    return {"limits": limits, "masters": masters, "surface": surface, "factor": factor}


def plan_view() -> None:
    cities = pd.read_csv(ROOT / "data/manual/cities.csv").set_index("city")
    names = sorted(cities.index)
    rank = st.sidebar.slider("Ranking at the start of the season", 31, 100, 45,
                             help="Decides which events the player enters directly and which only through "
                                  "qualifying. Ranks 31-100 only: see the note above the page.")
    budget = st.sidebar.number_input("Travel and lodging budget (USD)", 0, 250_000, 60_000, step=2_500,
                                     help="The most to spend on flights and lodging in the whole season, for the "
                                          "player and one coach. Prices are assumptions.")
    home = st.sidebar.selectbox("Home city", names, index=names.index("Madrid"),
                                help="Where the season starts and ends, and where the player flies home to "
                                     "between events far apart in time.")
    chosen = options()
    p = load_problem(rank, budget, home=tuple(cities.loc[home, ["lat", "lon"]]), require_masters=chosen["masters"],
                     **chosen["limits"])
    if chosen["surface"]:
        p.events = favour_surface(p.events, chosen["surface"], chosen["factor"])
    plan = milp(p)
    if plan is None:
        st.warning(no_route(p))
        return
    st.markdown(f"For a player ranked **{rank}** starting from **{home}** with **{budget:,.0f} USD**, the best "
                f"season has **{len(plan)} tournaments** and **{p.points(plan):.0f} expected points**. It spends "
                f"{p.cost(plan):,.0f} USD ({p.cost(plan) / budget:.0%} of the budget)." if budget else "")
    draw((f"Best plan for rank {rank} from {home}", p, plan))
    cards(("Counted expected points", f"{p.points(plan):.0f}",
           {"help": "Expected ranking points that count under the ATP rule: the best results up to the counting limit."}),
          ("Tournaments", str(len(plan)), {"help": "How many tournaments the plan enters."}),
          ("Cost (USD)", f"{p.cost(plan):,.0f}", {"help": "Flights and lodging for the whole season, trips home included."}),
          ("Distance (km)", f"{p.km(plan):,.0f}", {"help": "Distance flown, trips home included."}))
    table(p, plan)
    values_view(p, plan)


def values_view(p, plan: list) -> None:
    """What each tournament is worth: one more solve per event, so about 45 seconds, only when asked."""
    st.markdown("#### What is each tournament worth?")
    st.caption("For a tournament in the plan: the points lost if you skip it. For one outside the plan: the points "
               "and money it costs to add it. Every number is the best season that still exists in that case.")
    # kept for the session under the inputs it was computed for, so other clicks do not lose it or recompute it
    key = hash((p.budget, p.home, p.max_weeks, p.require_masters, p.max_events, p.max_km, p.max_zones, tuple(plan),
                tuple(p.events.points.round(6)), tuple(p.events.qualifying)))
    kept = st.session_state.setdefault("tournament_values", {})
    if st.button("Compute the value of each tournament"):
        with st.spinner("Solving one season per tournament..."):
            kept[key] = tournament_values(p, plan)
    if key not in kept:
        return
    v = kept[key]
    shown = v.sort_values(["in_plan", "points_change"], ascending=[False, True]).assign(
        status=lambda d: d.in_plan.map({True: "In the plan", False: "Not in the plan"}),
        required=lambda d: d.required.map({True: "Yes (assumption)", False: ""}))
    st.dataframe(shown[["tournament", "city", "category", "week", "status", "required", "points", "points_change",
                        "cost_change"]], hide_index=True, width="stretch", column_config={
        "tournament": "Tournament", "city": "City", "category": "Category", "week": "Week", "status": "Status",
        "required": st.column_config.TextColumn("Required", help="Grand Slams are required by assumption."),
        "points": st.column_config.NumberColumn("Expected points", help="Points of this event alone."),
        "points_change": st.column_config.NumberColumn(
            "Change in season points", help="Skip it (in the plan) or add it (not in the plan): the best season "
                                            "that still exists changes by this many points."),
        "cost_change": st.column_config.NumberColumn("Change in cost (USD)", format="%.0f")})
    st.caption("A negative number is a loss, for example -11.7 means the season ends with 11.7 fewer points. "
               "A required Grand Slam can show a gain when skipped: requiring the Slams is an assumption, and that "
               "gain is what it costs. Empty: no season exists in that case, for example the budget cannot pay for it.")


def compare_view() -> None:
    players = players_in_band(31, 100)
    labels = [f"{r.name_first} {r.name_last} (rank {r.rank})" for r in players.itertuples()]
    index = st.sidebar.selectbox("Player", range(len(labels)), format_func=labels.__getitem__,
                                 help="Players ranked 31 to 100 at the start of 2025. Their real 2025 season is "
                                      "rebuilt from match results.")
    chosen = options()
    player = next(players.iloc[[index]].itertuples())
    who, season, p, plan = comparison(player, **chosen)
    actual, real = season.problem, season.events
    st.subheader(who)
    st.caption("Violet dashed line: the real 2025 season. Yellow line: the plan the model makes for the same money "
               "and home city.")
    changed = chosen["limits"] or chosen["masters"] or chosen["surface"]
    scores = None if changed or plan is None else stored_scores(player.player_id)
    if scores is not None:
        gap = round(scores.model_score) - round(scores.real_score)
        help = "Counted points, with the 2025 average points of each event's group as the yardstick."
        cards(("Real season, 2025 score", f"{scores.real_score:.0f}", {"help": help}),
              ("Model plan, 2025 score", f"{scores.model_score:.0f}", {"delta": f"{gap:+d} against real", "help": help}))
        verdict = "the same as" if gap == 0 else f"{abs(gap)} points {'above' if gap > 0 else 'below'}"
        st.markdown(f"#### The model's plan scores {verdict} the real season.")
        st.caption("Both are scored with the 2025 average points of each event's group, not with match results.")
    elif changed:
        st.info("No 2025 score: it is stored only for the model plan without scenario options.")

    routes = [("Real 2025 season", actual, real, "main draw")]
    if plan is None:
        st.warning(no_route(p))
        draw(*routes)
        table(actual, real, "main draw")
        return
    draw(*routes, ("Model plan", p, plan))

    st.markdown(f"#### What differs, for the same {season.budget:,.0f} USD and home city")
    mine, theirs = set(p.events.key.iloc[plan]), set(actual.events.key.iloc[real])
    cards(*((label, f"{new:,.0f}", {"delta": f"{new - old:+,.0f} against real", "delta_color": "off"})
            for label, new, old in (("Model: tournaments", len(plan), len(real)),
                                    ("Model: cost (USD)", p.cost(plan), season.budget),
                                    ("Model: distance (km)", p.km(plan), actual.km(real)))))
    for column, (title, keys) in zip(st.columns(3), (("Only the real season", theirs - mine),
                                                     ("In both", theirs & mine),
                                                     ("Only the model plan", mine - theirs))):
        with column.container(border=True):
            st.markdown(f"**{title} ({len(keys)})**")
            st.write(", ".join(sorted(keys)) or "none")

    st.caption("In the tables, expected points come from 2022-2024. The model maximises them, so they favour it.")
    left, right = st.tabs(["Real 2025 itinerary", "Model itinerary"])
    with left:
        st.write(f"{real_score(season, actual.events.points.to_numpy()):.0f} counted expected points (2022-2024 averages, "
                 "so not the 2025 score above)")
        table(actual, real, "main draw")
    with right:
        st.write(f"{p.points(plan):.0f} counted expected points (2022-2024 averages, so not the 2025 score above)")
        table(p, plan)


def against_diagonal(data: pd.DataFrame, x: str, y: str, x_title: str, y_title: str, name: str) -> None:
    """Scatter with the line y = x, equal scales on both axes."""
    top = float(data[[x, y]].max().max()) * 1.05
    scale = alt.Scale(domain=[0, top])
    points = alt.Chart(data).mark_circle(size=80, color=MODEL, opacity=0.85).encode(
        x=alt.X(x, type="quantitative", title=x_title, scale=scale),
        y=alt.Y(y, type="quantitative", title=y_title, scale=scale),
        tooltip=[name, alt.Tooltip(x, type="quantitative", format=".0f"),
                 alt.Tooltip(y, type="quantitative", format=".0f")])
    line = alt.Chart(pd.DataFrame({"v": [0, top]})).mark_line(color="#9aa3b8", strokeDash=[4, 4]).encode(
        x="v:Q", y="v:Q")
    st.altair_chart(line + points, use_container_width=True)


def trust_view() -> None:
    summary = pd.read_csv(ROOT / "reports/evaluation_summary.csv").set_index(["variant", "measure"])
    players = pd.read_csv(ROOT / "reports/evaluation_players.csv").dropna(subset=["model_score"])
    groups = pd.read_csv(ROOT / "reports/evaluation_groups.csv").query("route == 'direct'")

    st.markdown("#### The solver is exact. Its inputs are estimates.")
    st.write("For the model as stated, the integer program returns a proven optimum, and on 40 small random "
             "cases it matches trying every possible plan. That says nothing about how well expected points "
             "predict a real season. The numbers below do.")

    for band, column in zip(BANDS, st.columns(2)):
        s = summary[band]
        with column:
            st.markdown(f"### Ranks {band.replace('-', ' to ')}")
            n = len(players[players.band == band])
            st.metric("Players where the model plan scores higher than the real season",
                      f"{s['base', 'model_higher_score']:.0f} of {n}", border=True)
            st.write(f"If 250s and 500s are not split by field strength: "
                     f"{s['no_strength_split', 'model_higher_score']:.0f} of {n}.")
            against_diagonal(players[players.band == band], "real_score", "model_score", "Real season score",
                             "Model plan score", "name")
            st.caption("One dot per player. Above the dashed line the model plan scores higher.")
            st.metric("Typical (median) change of an event group's points, 2022-2024 to 2025",
                      f"{s['base', 'group_median_abs_change_pct']:.0f}%", border=True)
            st.write(f"Rank correlation between the two: {s['base', 'group_spearman']:.2f} (1 is a perfect order).")
            against_diagonal(groups[groups.band == band], "expected_2022_2024", "mean_2025",
                             "Expected from 2022-2024", "Average in 2025", "group")
            st.caption("One dot per event group, direct entry. On the line the expectation held exactly.")

    st.markdown("""#### Read with care
- Of the 70 studied players (30 and 40 per band), three in ranks 61-100 have no plan because their budget does not cover the four required Grand Slams.
- The scores are group averages, not match results. They do not show what a player would have earned.
- Real seasons include tour-level events only. A gap filled with a Challenger is priced as a flight home.
- Travel and lodging prices are assumptions.""")


st.set_page_config(page_title="ATP Tour Route Optimization", layout="wide")
st.title("ATP Tour Route Optimization")
st.write("Which 2025 tournaments should a player ranked 31 to 100 play, within a travel budget?")
with st.expander("Why only ranks 31 to 100? There is no rank 1 here"):
    st.markdown("""- The top 30 are bound by ATP commitment rules on which events to play. The model does not include them.
- Expected points were estimated only from players ranked 31 to 60 and 61 to 100. Using them for a top player would give meaningless results.
- Travel and lodging prices are assumptions, not measured costs.""")
view = st.radio("View", [PLAN, COMPARE, TRUST], horizontal=True, label_visibility="collapsed")
st.caption({PLAN: "Set a ranking, budget and home city in the sidebar. The model returns the tournaments that "
                  "earn the most expected ranking points within the budget.",
            COMPARE: "Pick a player in the sidebar. Their real 2025 season is shown next to the plan the model "
                     "would have made for the same money.",
            TRUST: "How far to trust the model: the results over all 70 studied players, and how well the "
                   "2022-2024 expectations held in 2025."}[view])
if view == PLAN:
    plan_view()
elif view == COMPARE:
    compare_view()
else:
    trust_view()


with st.expander("About this tool, its data and its limits"):
    st.markdown("""A term project for CSE 413 Optimization Theory and Applications (Akdeniz University). The model is a
0-1 integer linear program on the 2025 tournament calendar, solved exactly with HiGHS. Code and paper:
[github.com/zeyneptanrivermis/atp-tour-optimization](https://github.com/zeyneptanrivermis/atp-tour-optimization).

**Data.** Match results and rankings: Jeff Sackmann / Tennis Abstract, CC BY-NC-SA 4.0. Points tables, counting rule
and calendar: ATP 2025 Official Rulebook and Tour Calendar. City coordinates checked with Open-Meteo (GeoNames,
CC BY 4.0). Map outlines: Natural Earth, public domain.

**Assumptions, not data.** Flights cost 400 USD plus 0.20 USD per km, lodging 2,000 USD per tournament week, the
player travels with one coach, and qualifying is open to every player in the range. The player's ranking stays at its
start-of-season value, and the model has no Challenger events, wild cards or injuries.""")
