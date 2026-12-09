"""Experiments 2, 3, 4, 5 and 7 of the roadmap, all with the exact solver.

Run: python3 -m src.evaluation.experiments
"""
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pandas as pd

from src.features.expected_points import HISTORY, build, load
from src.optimization import problem
from src.optimization.problem import ROOT, favour_surface, load_problem
from src.optimization.solvers import milp

RANKS = (45, 80)
QUALIFYING_RANK = 95  # at the base budget 45 and 80 never enter qualifying
BUDGETS = range(27_500, 100_001, 2_500)
LP_BUDGETS = (45_000, 60_000, 75_000, 90_000)
BASE_BUDGET = 60_000  # budget still binds here, so assumptions can move the plan
OTHER_RANKS = (35, 45, 55, 65, 80, 95)
# experiment 4, one change at a time: constants in problem.py, then Problem arguments
CONSTANTS = {name: (round(getattr(problem, name) * 0.7, 3), round(getattr(problem, name) * 1.3, 3))
             for name in ("TRAVEL_FIXED", "TRAVEL_PER_KM", "LODGING_PER_WEEK")}
CONSTANTS["QUALIFYING_NIGHTS"] = (0, 4)
MAX_WEEKS = (2, 3, 5, 6)  # not 1: a Grand Slam alone lasts two weeks
MAX_EVENTS = (10, 14, 18)  # e.g. returning from injury; cap and rest scenarios follow Meier (2025)
MAX_ZONES = (3, 6)  # jet lag, between back-to-back events
SURFACES = ("Clay", "Hard")
SURFACE_FACTOR = 1.3
KM_STEPS = 15  # caps between the shortest possible season and the distance of the unlimited plan
HOME_GAPS = (2, 4, None)  # base: home after 3 free weeks; None: never
HOMES = ("Miami", "Buenos Aires", "Tokyo")  # base home is Madrid


def jaccard(a: set, b: set) -> float:
    """Jaccard index of two sets [jaccard1912]."""
    return len(a & b) / len(a | b) if a | b else 1.0


def solve(p) -> dict:
    """The optimal plan as a result row; points is missing when no plan exists."""
    plan = milp(p)
    if plan is None:
        return {"points": None, "events": None, "cost": None, "route": ""}
    assert not p.violations(plan), p.violations(plan)
    return {"points": round(p.points(plan), 1), "events": len(plan), "cost": round(p.cost(plan)),
            "route": "; ".join(p.events.key.iat[i] for i in plan)}


def similarity(row: dict, base: dict):
    if row["points"] is None:
        return None
    return round(jaccard(set(row["route"].split("; ")), set(base["route"].split("; "))), 2)


@contextmanager
def constant(name: str, value: float):
    old = getattr(problem, name)
    setattr(problem, name, value)
    try:
        yield
    finally:
        setattr(problem, name, old)


def budget_curve() -> pd.DataFrame:
    rows = []
    for rank in RANKS:
        for masters in (False, True):
            previous = None
            for budget in BUDGETS:
                row = solve(load_problem(rank, budget, require_masters=masters))
                kept = similarity(row, previous) if previous and previous["points"] is not None else None
                rows.append({"rank": rank, "required": "slams+masters" if masters else "slams", "budget": budget,
                             "jaccard_with_previous_budget": kept} | row)
                previous = row
    return pd.DataFrame(rows)


def lp_relaxation() -> pd.DataFrame:
    rows = []
    for rank in RANKS:
        for budget in LP_BUDGETS:
            p = load_problem(rank, budget)
            lp, best = milp(p, relax=True), p.points(milp(p))
            # the price is a property of the LP only; the integer gain from 5000 USD more is shown next to it
            richer = load_problem(rank, budget + 5_000)
            rows.append({"rank": rank, "budget": budget, "integer_points": round(best, 2),
                         "lp_points": round(lp["points"], 2),
                         "gap_pct": round(100 * (lp["points"] - best) / best, 3),
                         "lp_points_per_1000usd": round(1000 * lp["budget_price"], 3),
                         "integer_gain_per_1000usd": round((richer.points(milp(richer)) - best) / 5, 3)})
    return pd.DataFrame(rows)


def qualifying_nights() -> list:
    """The qualifying-nights rows again, for a rank whose plan does use qualifying."""
    base = solve(load_problem(QUALIFYING_RANK, BASE_BUDGET))
    rows = [{"rank": QUALIFYING_RANK, "parameter": "base", "value": "", "jaccard_with_base": 1.0} | base]
    for value in CONSTANTS["QUALIFYING_NIGHTS"]:
        with constant("QUALIFYING_NIGHTS", value):
            row = solve(load_problem(QUALIFYING_RANK, BASE_BUDGET))
        rows.append({"rank": QUALIFYING_RANK, "parameter": "QUALIFYING_NIGHTS", "value": value,
                     "jaccard_with_base": similarity(row, base)} | row)
    return rows


def sensitivity() -> pd.DataFrame:
    cities = pd.read_csv(ROOT / "data/manual/cities.csv").set_index("city")
    rows = []
    for rank in RANKS:
        base = solve(load_problem(rank, BASE_BUDGET))

        def record(parameter, value, row):
            rows.append({"rank": rank, "parameter": parameter, "value": value,
                         "jaccard_with_base": similarity(row, base)} | row)

        record("base", "", base)
        for name, values in CONSTANTS.items():
            for value in values:
                with constant(name, value):
                    record(name, value, solve(load_problem(rank, BASE_BUDGET)))
        for gap in HOME_GAPS:
            record("home_gap", "never" if gap is None else gap,
                   solve(load_problem(rank, BASE_BUDGET, home_gap=gap)))
        for weeks in MAX_WEEKS:
            record("max_weeks", weeks, solve(load_problem(rank, BASE_BUDGET, max_weeks=weeks)))
        for name, values in (("max_events", MAX_EVENTS), ("max_zones", MAX_ZONES)):
            for value in values:
                record(name, value, solve(load_problem(rank, BASE_BUDGET, **{name: value})))
        for surface in SURFACES:  # the points change by construction; read the route overlap
            p = load_problem(rank, BASE_BUDGET)
            p.events = favour_surface(p.events, surface, SURFACE_FACTOR)
            record("surface", surface, solve(p))
        for city in HOMES:
            home = tuple(cities.loc[city, ["lat", "lon"]])
            record("home", city, solve(load_problem(rank, BASE_BUDGET, home=home)))
    return pd.DataFrame(rows + qualifying_nights())


def tradeoff() -> pd.DataFrame:
    """Points against distance flown: the epsilon-constraint method (Haimes et al., 1971) on a km cap.

    Among the plans with the most points under a cap the shortest is taken, so no point of the curve is
    dominated. The question is Meier's (2025), who weighted distance in the objective instead.
    """
    rows = []
    for rank in RANKS:
        p = load_problem(rank, BASE_BUDGET)
        nothing = replace(p, events=p.events.assign(points=0.0))  # only the distance is left to minimise
        shortest, longest = p.km(milp(nothing, tie="km")), p.km(milp(p, tie="km"))
        for cap in np.linspace(shortest, longest, KM_STEPS):
            q = replace(p, max_km=float(cap) + 0.5)  # the ends are themselves plan distances
            plan = milp(q, tie="km")
            assert plan is not None and not q.violations(plan)
            rows.append({"rank": rank, "max_km": round(cap), "km": round(q.km(plan)),
                         "points": round(q.points(plan), 1), "events": len(plan), "cost": round(q.cost(plan)),
                         "route": "; ".join(q.events.key.iat[i] for i in plan)})
    return pd.DataFrame(rows).drop_duplicates(["rank", "km", "points"])


def unsplit_points(events: pd.DataFrame, flat: pd.Series) -> np.ndarray:
    """Points per event when direct entry is estimated without the field split (flat: indexed by key)."""
    without = flat[events.key].to_numpy()
    # the qualifying cap of load_problem follows the unsplit direct estimate too
    return np.where(events.qualifying, np.minimum(events.qual_expected_points, without), without)


def strength_split() -> pd.DataFrame:
    """Experiment 5: does the plan change when strong and weak fields are not told apart?"""
    tournaments = pd.read_csv(ROOT / "data/processed/tournaments.csv")
    pooled = build(tournaments, pd.concat([load(y) for y in HISTORY]), split_fields=False)
    rows = []
    for rank in RANKS:
        flat = pooled[pooled.band == ("31-60" if rank <= 60 else "61-100")].set_index("key").expected_points
        for budget in LP_BUDGETS:
            p = load_problem(rank, budget)
            base = solve(p)
            q = load_problem(rank, budget)
            q.events["points"] = unsplit_points(q.events, flat)
            other = solve(q)
            keys = base["route"].split("; ")
            base_under_other = q.points([i for i, k in enumerate(q.events.key) if k in keys])
            rows.append({"rank": rank, "budget": budget, "jaccard": similarity(other, base),
                         "split_plan_points": base["points"], "no_split_plan_points": other["points"],
                         "split_plan_scored_without_split": round(base_under_other, 1),
                         "no_split_route": other["route"]})
    return pd.DataFrame(rows)


def ranks() -> pd.DataFrame:
    """Experiment 7. Jaccard is against the middle rank of the same band (45 or 80)."""
    rows = []
    for budget in (BASE_BUDGET, 90_000):
        middle = {r: solve(load_problem(r, budget)) for r in RANKS}
        for rank in OTHER_RANKS:
            p = load_problem(rank, budget)
            row = solve(p)
            rows.append({"rank": rank, "budget": budget,
                         "jaccard_with_band_middle": similarity(row, middle[45 if rank <= 60 else 80]),
                         "qualifying_available": int(p.events.qualifying.sum())} | row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for name, experiment in (("budget", budget_curve), ("lp", lp_relaxation), ("sensitivity", sensitivity),
                             ("strength_split", strength_split), ("ranks", ranks),
                             ("tradeoff", tradeoff)):
        out = experiment()
        out.to_csv(ROOT / f"reports/exp_{name}.csv", index=False)
        print(f"--- {name} -> reports/exp_{name}.csv")
        shown = out.drop(columns=[c for c in out.columns if c.endswith("route")])
        print(shown.to_string(index=False))
