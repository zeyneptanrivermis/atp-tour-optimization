"""Browser interface for the demo, run locally.

Run: make ui    (or: python -m streamlit run src/app.py)
"""
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.data.players import players_in_band
from src.demo import comparison, itinerary, no_route, stored_scores
from src.evaluation.season_2025 import real_score
from src.optimization.problem import MAX_CONSECUTIVE_WEEKS, ROOT, favour_surface, load_problem
from src.optimization.solvers import milp
from src.visualization.interactive import route_page

PLAN, COMPARE = "Plan a season", "Compare with a real 2025 season"


def table(p, plan: list, main_label: str = "direct") -> None:
    t = itinerary(p, plan, main_label).astype({"week": str})
    money = st.column_config.NumberColumn(format="%.0f")
    st.dataframe(t, hide_index=True, width="stretch", column_config={"travel_usd": money, "lodging_usd": money})


def summary(p, plan: list, points: float) -> None:
    for column, (label, value) in zip(st.columns(4), (("Counted expected points", f"{points:.0f}"),
                                                     ("Tournaments", str(len(plan))),
                                                     ("Cost (USD)", f"{p.cost(plan):,.0f}"),
                                                     ("Distance (km)", f"{p.km(plan):,.0f}"))):
        column.metric(label, value)


def draw(*routes) -> None:
    components.html(route_page(*routes), height=620)


def options() -> dict:
    """The scenario settings shared by both views; all off by default."""
    with st.sidebar.expander("Scenario options"):
        masters = st.checkbox("Require the mandatory Masters 1000")
        weeks = st.number_input("Most consecutive weeks", 1, 12, MAX_CONSECUTIVE_WEEKS)
        events = st.number_input("Most tournaments", 0, 40, None, placeholder="no limit")
        km = st.number_input("Most kilometres", 0, 500_000, None, step=5_000, placeholder="no limit")
        zones = st.number_input("Most time zones back to back", 0, 12, None, placeholder="no limit")
        surface = st.selectbox("Better on surface (assumption)", ["Clay", "Grass", "Hard"], index=None,
                               placeholder="none")
        factor = st.slider("Points factor on that surface", 1.0, 2.0, 1.3, 0.1, disabled=surface is None)
    limits = {name: value for name, value in (("max_events", events), ("max_km", km), ("max_zones", zones))
              if value is not None}
    if weeks != MAX_CONSECUTIVE_WEEKS:
        limits["max_weeks"] = weeks
    return {"limits": limits, "masters": masters, "surface": surface, "factor": factor}


def plan_view() -> None:
    cities = pd.read_csv(ROOT / "data/manual/cities.csv").set_index("city")
    names = sorted(cities.index)
    rank = st.sidebar.slider("Ranking at the start of the season", 31, 100, 45)
    budget = st.sidebar.number_input("Travel and lodging budget (USD)", 0, 250_000, 60_000, step=2_500)
    home = st.sidebar.selectbox("Home city", names, index=names.index("Madrid"))
    chosen = options()
    p = load_problem(rank, budget, home=tuple(cities.loc[home, ["lat", "lon"]]), require_masters=chosen["masters"],
                     **chosen["limits"])
    if chosen["surface"]:
        p.events = favour_surface(p.events, chosen["surface"], chosen["factor"])
    plan = milp(p)
    if plan is None:
        st.warning(no_route(p))
        return
    summary(p, plan, p.points(plan))
    draw((f"Rank {rank}, home {home}", p, plan))
    table(p, plan)


def compare_view() -> None:
    players = players_in_band(31, 100)
    labels = [f"{r.name_first} {r.name_last} (rank {r.rank})" for r in players.itertuples()]
    index = st.sidebar.selectbox("Player", range(len(labels)), format_func=labels.__getitem__)
    chosen = options()
    player = next(players.iloc[[index]].itertuples())
    who, season, p, plan = comparison(player, **chosen)
    actual, real = season.problem, season.events
    st.subheader(who)
    changed = chosen["limits"] or chosen["masters"] or chosen["surface"]
    scores = None if changed or plan is None else stored_scores(player.player_id)
    if scores is not None:
        st.markdown("**Scored with 2025 group averages** (the comparison to quote)")
        left, right = st.columns(2)
        left.metric("Real season", f"{scores.real_score:.0f}")
        right.metric("Model plan", f"{scores.model_score:.0f}")
    elif changed:
        st.info("No 2025 score: it is stored only for the model plan without scenario options.")
    st.caption("The expected points below (2022-2024) are what the model maximises, so they favour the model.")
    routes = [("Real 2025 season", actual, real, "main draw")]
    if plan is None:
        st.warning(no_route(p))
    else:
        routes.append(("Model plan", p, plan))
    draw(*routes)
    st.markdown("#### Real 2025 season")
    summary(actual, real, real_score(season, actual.events.points.to_numpy()))
    table(actual, real, "main draw")
    if plan is not None:
        st.markdown(f"#### Model plan, same budget ({season.budget:,.0f} USD) and home")
        summary(p, plan, p.points(plan))
        table(p, plan)


st.set_page_config(page_title="ATP Tour Route Optimization", layout="wide")
st.title("ATP Tour Route Optimization")
st.caption("The 2025 season of a player ranked 31-100. Travel and lodging prices are assumptions.")
view = st.sidebar.radio("View", [PLAN, COMPARE])
if view == PLAN:
    plan_view()
else:
    compare_view()
