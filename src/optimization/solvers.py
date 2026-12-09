"""Exact MILP (HiGHS), a ratio greedy baseline (points per extra dollar) and simulated annealing.

Sources (keys as in paper/references.bib): HiGHS [huangfu2018]; the value-per-cost ratio rule of the
knapsack problem [dantzig1957]; simulated annealing [kirkpatrick1983].

Run: python3 -m src.optimization.solvers
"""
import math
import random
import time
from collections import defaultdict
from dataclasses import replace
from functools import partial

import highspy
import pandas as pd

from src.optimization.problem import MAX_REPLACED, ROOT, Problem, distance_km, load_problem, travel_cost


def milp(p: Problem, time_limit: float = None, info: dict = None, relax: bool = False, tie: str = "cost"):
    """Best plan, or None when no plan exists (the budget is below the cheapest season).

    tie: what to minimise among the plans with the most points, "cost" or "km" flown.

    time_limit: seconds per stage. A stage that runs out returns the best plan found so far (None if it
    found none); info then says so. info, if given, receives status, bound, points and seconds per stage.
    relax: solve the LP relaxation only. Returns {"points", "budget_price"} (price: points per extra USD).
    """
    info = {} if info is None else info
    began = time.perf_counter()
    ids = [i for i in range(len(p.events)) if p.events.eligible.iat[i] and i not in p.forbidden]
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("mip_rel_gap", 0.0)
    if time_limit is not None:
        h.setOptionValue("time_limit", float(time_limit))
    binary = (lambda: h.addVariable(lb=0, ub=1)) if relax else h.addBinary
    x = {i: binary() for i in ids}
    arcs = [("s", "e")] + [("s", i) for i in ids] + [(i, "e") for i in ids]
    start, end, first = p.calendar()  # once: per pair it dominated the model-building time
    arcs += [(i, j) for i in ids for j in ids if start[j] >= end[i] and not p.jetlag(i, j)]
    y = {a: binary() for a in arcs}

    def legs(i, j):
        """The flights an arc stands for."""
        if (i, j) == ("s", "e"):
            return []
        if i != "s" and j != "e" and p.via_home(first[j] - end[i]):
            return [(p.place(i), p.home), (p.home, p.place(j))]
        return [(p.home if i == "s" else p.place(i), p.home if j == "e" else p.place(j))]

    # one path from s to e that visits exactly the chosen events
    into, out_of = defaultdict(list), defaultdict(list)
    for i, j in arcs:
        out_of[i].append(y[i, j])
        into[j].append(y[i, j])
    h.addConstr(h.qsum(out_of["s"]) == 1)
    h.addConstr(h.qsum(into["e"]) == 1)
    for k in ids:
        h.addConstr(h.qsum(into[k]) == x[k])
        h.addConstr(h.qsum(out_of[k]) == x[k])
    spent = (h.qsum(sum(travel_cost(*leg) for leg in legs(*a)) * y[a] for a in arcs)
             + h.qsum(p.lodging(i) * x[i] for i in ids))
    budget_row = h.addConstr(spent <= p.budget)
    for i in p.required:
        h.addConstr(x[i] == 1)
    # z[w] = 1 if week w is played; at most max_weeks of any max_weeks + 1 in a row
    z = {w: h.addVariable(lb=0, ub=1) for w in sorted({w for i in ids for w in p.played_weeks(i)})}
    # events sharing a blocked week exclude each other, so their sum bounds z (tighter LP relaxation)
    for w in z:
        blocking = [x[i] for i in ids if w in p.weeks(i)]
        if blocking:
            h.addConstr(z[w] >= sum(blocking))
        for i in ids:
            if w in p.played_weeks(i) and w not in p.weeks(i):
                h.addConstr(z[w] >= x[i])
    for t in z:
        window = [z[w] for w in range(t, t + p.max_weeks + 1) if w in z]
        if len(window) > p.max_weeks:
            h.addConstr(sum(window) <= p.max_weeks)
    # 9.03.B: any number of events may be played. w[i] = "other" result i is one of those that count.
    others = [i for i in ids if p.as_other[i]]
    w = {i: binary() for i in others}
    for i in others:
        h.addConstr(w[i] <= x[i])
    # replacements: u[i] = Masters result i is given up, v[j] = result j counts in its place
    replaceable = [i for i in ids if p.replaceable[i]]
    replacers = sorted((j for j in ids if p.replacer[j]), key=lambda j: start[j])
    if not replaceable or not replacers:
        replaceable, replacers = [], []
    u = {i: binary() for i in replaceable}
    v = {j: binary() for j in replacers}
    for i in u:
        h.addConstr(u[i] <= x[i])
    for j in v:
        h.addConstr(v[j] <= w[j])
    if v:
        h.addConstr(h.qsum(list(v.values())) <= MAX_REPLACED)
        h.addConstr(h.qsum(list(u.values())) <= MAX_REPLACED)
    # up to every start of a replacing event, there are at least as many Masters already over (Hall)
    for week in sorted({int(start[j]) for j in replacers}):
        taken = [v[j] for j in replacers if start[j] <= week]
        over = [u[i] for i in replaceable if end[i] <= week]
        h.addConstr(h.qsum(taken) <= (h.qsum(over) if over else 0))
    if w:
        h.addConstr(h.qsum(list(w.values())) - (h.qsum(list(v.values())) if v else 0) <= p.other_slots)
    if p.max_events is not None and ids:
        h.addConstr(h.qsum([x[i] for i in ids]) <= p.max_events)
    if p.max_km is not None or tie == "km":
        flown = h.qsum(sum(distance_km(*leg) for leg in legs(*a)) * y[a] for a in arcs)
    if p.max_km is not None:
        h.addConstr(flown <= p.max_km)

    points = h.qsum(float(p.events.points.iat[i]) * (w[i] if i in w else x[i]) for i in ids)
    if u:
        points = points - h.qsum(float(p.events.points.iat[i]) * u[i] for i in u)

    def solve(stage, run, objective):
        start = time.perf_counter()
        run(objective)
        status = h.getModelStatus()
        info[f"{stage}_seconds"] = time.perf_counter() - start
        info[f"{stage}_status"] = h.modelStatusToString(status)
        allowed = [highspy.HighsModelStatus.kOptimal, highspy.HighsModelStatus.kInfeasible]
        assert status in allowed + ([highspy.HighsModelStatus.kTimeLimit] if time_limit is not None else []), status
        return status

    def chosen():
        """Events of the current solution, or None when there is none."""
        if h.getInfo().primal_solution_status != highspy.kSolutionStatusFeasible:
            return None
        return p.route([i for i in ids if h.val(x[i]) > 0.5])

    info["build_seconds"] = time.perf_counter() - began
    status = solve("points", h.maximize, points)
    if status == highspy.HighsModelStatus.kInfeasible:
        return None
    if relax:
        return {"points": h.getObjectiveValue(), "budget_price": abs(h.getSolution().row_dual[budget_row.index])}
    info["bound"] = h.getInfo().mip_dual_bound
    info["points"] = h.getInfo().objective_function_value  # must equal Problem.points of the plan
    best = chosen()
    if status != highspy.HighsModelStatus.kOptimal:
        return best
    # many events share the same expected points: among the best plans take the cheapest (or shortest)
    h.addConstr(points >= h.getObjectiveValue() - 1e-6)
    solve("cost", h.minimize, flown if tie == "km" else spent)
    cheaper = chosen()
    return best if cheaper is None else cheaper


def cheapest(p: Problem) -> list:
    """The least expensive season that satisfies every rule except the budget."""
    return milp(replace(p, budget=float("inf"), events=p.events.assign(points=0.0)))


def greedy(p: Problem):
    """Repeatedly add the feasible event with the most points per extra dollar of route cost.

    shortcut: gives up if the required events alone exceed the budget, although an extra event could make
    that route cheaper by avoiding a return home; the MILP handles it.
    """
    plan = p.required
    if p.violations(plan):
        return None
    while True:
        base = p.cost(plan)
        scored = p.points(plan)
        # gain, not the event's own points: a replacement gives up a Masters result
        options = {i: p.points(plan + [i]) - scored for i in range(len(p.events))
                   if i not in plan and p.events.points.iat[i] > 0 and not p.violations(plan + [i])}
        options = {i: gain for i, gain in options.items() if gain > 1e-9}
        if not options:
            return p.route(plan)
        # an event that saves a return home can cost nothing or less: floor at 1 USD, so it is taken first
        plan.append(max(options, key=lambda i: options[i] / max(p.cost(plan + [i]) - base, 1.0)))


def anneal(p: Problem, iters: int = 20_000, t0: float = 10.0, t1: float = 0.01, seed: int = 0):
    """Simulated annealing over feasible plans only, starting from the greedy plan, so never worse than greedy.

    Moves: add, remove or swap one optional event; infeasible neighbours are rejected.
    The walk sees points only; the best plan kept is the cheapest among the highest-scoring ones visited.
    """
    rng = random.Random(seed)
    start = greedy(p)
    if start is None:
        return None
    required = set(p.required)
    optional = [i for i in range(len(p.events)) if p.events.eligible.iat[i] and i not in required
                and i not in p.forbidden]
    rank = lambda s: (round(p.points(s), 6), -p.cost(s))  # round: float sums depend on order
    plan, cur = set(start), p.points(start)
    best, best_rank = set(plan), rank(plan)
    for k in range(iters):
        t = t0 * (t1 / t0) ** (k / iters)  # geometric cooling
        inside = [i for i in optional if i in plan]
        outside = [i for i in optional if i not in plan]
        r, new = rng.random(), set(plan)
        if inside and (r < 0.2 or not outside):
            new.remove(rng.choice(inside))
        elif inside and r < 0.6:
            new.remove(rng.choice(inside))
            new.add(rng.choice(outside))
        elif outside:
            new.add(rng.choice(outside))
        else:
            break  # nothing optional to move
        if p.violations(list(new)):
            continue
        s = p.points(new)
        # an added event that neither counts nor saves money would only use up the budget
        if len(new) > len(plan) and s <= cur and p.cost(new) >= p.cost(plan):
            continue
        if s >= cur or rng.random() < math.exp((s - cur) / t):
            plan, cur = new, s
            if (r_new := rank(plan)) > best_rank:
                best, best_rank = set(plan), r_new
    return p.route(list(best))


SA_SEEDS = range(10)  # one seed says little about a randomised method


if __name__ == "__main__":
    rows, timings = [], []
    for rank in (45, 80):  # middle of the two ranking bands
        for require_masters, budgets in ((False, (45_000, 60_000, 75_000, 90_000)), (True, (70_000, 80_000, 90_000))):
            for budget in budgets:
                p = load_problem(rank, budget, require_masters=require_masters)
                runs = [("milp", None, milp), ("greedy", None, greedy)]
                runs += [("anneal", s, partial(anneal, seed=s)) for s in SA_SEEDS]
                for name, seed, solve in runs:
                    start = time.perf_counter()
                    plan = solve(p)
                    row = {"rank": rank, "required": "slams+masters" if require_masters else "slams",
                           "budget": budget, "method": name, "seed": seed,
                           "feasible": plan is not None}
                    # times change on every run, so they go to their own file and plans.csv stays stable
                    timings.append(row | {"seconds": round(time.perf_counter() - start, 3)})
                    if plan is not None:
                        assert not p.violations(plan), p.violations(plan)
                        row |= {"points": round(p.points(plan), 1), "events": len(plan), "cost": round(p.cost(plan)),
                                "route": "; ".join(p.events.key.iat[i] for i in plan)}
                    rows.append(row)
        for require_masters in (True, False):
            p = load_problem(rank, float("inf"), require_masters=require_masters)
            print(f"rank {rank}, cheapest possible season (masters={require_masters}): {p.cost(cheapest(p)):.0f} USD")
    out = pd.DataFrame(rows).astype({"seed": "Int64"})
    out.to_csv(ROOT / "reports/plans.csv", index=False)
    pd.DataFrame(timings).astype({"seed": "Int64"}).to_csv(ROOT / "reports/timings.csv", index=False)
    # gap to the optimum in percent, over all feasible scenarios (and all seeds for annealing)
    scenario = ["rank", "required", "budget"]
    best = out[out.method == "milp"].set_index(scenario).points.rename("optimum")
    g = out[out.feasible].join(best, on=scenario)
    g["gap"] = 100 * (1 - g.points / g.optimum)
    # split by scenario type: annealing solves every slams+masters case, which would flatter the pooled figure
    print(g.groupby(["required", "method"]).gap.agg(runs="size", optimal=lambda x: (x < 1e-9).sum(), mean="mean",
                                      median="median", worst="max").round(3).to_string())
    sa = g[g.method == "anneal"].groupby(scenario).gap.agg(
        optimal=lambda x: (x < 1e-9).sum(), mean="mean", median="median", worst="max")
    print(sa.round(2).to_string())
    print(pd.DataFrame(timings).groupby("method").seconds.describe()[["min", "50%", "max"]].to_string())
    print("-> reports/plans.csv, reports/timings.csv")
