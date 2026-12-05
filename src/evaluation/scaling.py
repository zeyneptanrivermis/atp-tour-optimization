"""Experiment 6: exact MILP against greedy and simulated annealing on synthetic instances of growing size.

Run: python3 -m src.evaluation.scaling
"""
import random
import time
from functools import partial

import pandas as pd

from src.optimization.problem import BASE_SLOTS, HOME, LODGING_PER_WEEK, ROOT, Problem, travel_cost
from src.optimization.solvers import anneal, greedy, milp

SIZES = (60, 120, 200, 500, 1000)
INSTANCES = range(3)  # per size
SA_SEEDS = range(10)
# annealing is also run with iterations growing with the size, so it is not judged on a fixed budget only
LONG_ITERS_PER_EVENT = 400
LONG_SEEDS = range(3)
TIME_LIMIT = 60.0  # seconds per MILP stage
REAL_EVENTS = 59  # the 2025 calendar, used to scale the counting limit


def instance(n: int, seed: int) -> Problem:
    """n events with 3-5 starting each week, anywhere in the world.

    Points rise with the weeks (lodging) but not with the location: tying them to the distance from home
    would make a far-away cluster a hidden jackpot that only a global method finds. The budget pays for
    about half of the counting limit, and that limit grows with n.
    """
    rng = random.Random(1000 * n + seed)
    rows, week = [], 1
    while len(rows) < n:
        for _ in range(min(rng.randint(3, 5), n - len(rows))):
            weeks = 2 if rng.random() < 0.15 else 1
            lat, lon = rng.uniform(-40, 60), rng.uniform(-120, 150)
            points = round(weeks * rng.uniform(20, 60), 2)  # the scale of the real expected points
            rows.append([f"e{len(rows)}", points, week, weeks, weeks, lat, lon, False, False, True])
        week += 1
    events = pd.DataFrame(rows, columns=["key", "points", "start_week", "n_weeks", "duration_weeks", "lat", "lon",
                                         "mandatory", "slam", "eligible"])
    slots = round(BASE_SLOTS * n / REAL_EVENTS) + 4
    typical = LODGING_PER_WEEK * 1.15 + sum(travel_cost(HOME, (r[5], r[6])) for r in rows) / n
    return Problem(events, budget=0.5 * slots * typical, base_slots=slots)


def run(n: int, seed: int) -> list:
    p = instance(n, seed)
    base = {"events": n, "instance": seed, "slots": p.other_slots, "budget": round(p.budget)}
    info, rows = {}, []

    def record(method, plan, seconds, sa_seed=None, **extra):
        if plan is not None:
            assert not p.violations(plan), (method, p.violations(plan))
        rows.append(base | {"method": method, "sa_seed": sa_seed, "seconds": round(seconds, 2),
                            "points": None if plan is None else round(p.points(plan), 2),
                            "chosen": None if plan is None else len(plan)} | extra)

    start = time.perf_counter()
    plan = milp(p, time_limit=TIME_LIMIT, info=info)
    record("milp", plan, time.perf_counter() - start, bound=round(info["bound"], 2),
           **{k: round(v, 2) if isinstance(v, float) else v for k, v in info.items() if k not in ("bound", "points")})
    runs = [("greedy", None, partial(greedy, p))]
    runs += [("anneal", s, partial(anneal, p, seed=s)) for s in SA_SEEDS]
    runs += [("anneal_long", s, partial(anneal, p, iters=LONG_ITERS_PER_EVENT * n, seed=s)) for s in LONG_SEEDS]
    for name, sa_seed, solve in runs:
        start = time.perf_counter()
        plan = solve()
        record(name, plan, time.perf_counter() - start, sa_seed)
    return rows


def with_gap(results: pd.DataFrame) -> pd.DataFrame:
    """Adds below_bound_pct: distance (percent) below the MILP's proven upper bound of the same instance."""
    key = ["events", "instance"]
    bound = results[results.method == "milp"].set_index(key).bound
    r = results.join(bound.rename("upper"), on=key)
    r["below_bound_pct"] = 100 * (1 - r.points / r.upper)
    return r


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Per size: medians of time and of the gap to the bound."""
    r = with_gap(results)
    out = r.groupby(["events", "method"])[["seconds", "below_bound_pct"]].median()
    out["solved_to_optimality"] = r[r.method == "milp"].assign(
        done=lambda m: m.points_status.eq("Optimal")).groupby(["events", "method"]).done.sum()
    return out.round(2)


if __name__ == "__main__":
    rows = []
    for n in SIZES:
        for seed in INSTANCES:
            rows += run(n, seed)
            m = [r for r in rows if r["method"] == "milp"][-1]
            print(f"n={n} instance {seed}: milp {m['seconds']}s {m['points_status']}, "
                  f"points {m['points']} bound {m['bound']}", flush=True)
            pd.DataFrame(rows).to_csv(ROOT / "reports/scaling.csv", index=False)
    results = pd.DataFrame(rows)
    results = results.astype({c: "Int64" for c in ("sa_seed", "chosen")})
    results.to_csv(ROOT / "reports/scaling.csv", index=False)
    print(summarise(results).to_string())
    print("-> reports/scaling.csv")
