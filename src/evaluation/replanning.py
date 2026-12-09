"""Does planning again after every tournament beat one plan made before the season?

A season is drawn at random (as in src.evaluation.uncertainty). The player follows the plan; after each
tournament its real result is known, the money and the counting limit are updated by the model itself, and
the rest of the season is planned again. Only results already played are used, never later ones.

How: the played tournaments are `must`, the ones that are over but were not played are `forbidden`, and the
points of a played tournament are its drawn result. The same MILP then does the rest. The route has to pass
through the played tournaments, so the position, the money left, the counting rule and the rest rule need no
new code.

Compared on the same draws: a fixed plan; a fixed plan made as if two more results counted (the insurance
of src.evaluation.uncertainty, which is the cheap way to gain from luck); and the plan made again.
Limits: ranking and entry cut-offs stay as at the start of the season, draws are independent, no injuries.

Run: python3 -m src.evaluation.replanning      (about 30 minutes)
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from src.evaluation.uncertainty import BUDGET, RANKS, result_samples, samples_for
from src.optimization.problem import ROOT, Problem, counted, load_problem
from src.optimization.solvers import milp

DRAWS = 150


def score(p: Problem, plan: list, values: np.ndarray) -> float:
    """Counted points of the plan, with the season's drawn results, by the ranking rule."""
    start, end, _ = p.calendar()
    return counted(plan, values, p.as_other, p.other_slots, (p.replaceable, p.replacer, start, end))


def replan(p: Problem, values: np.ndarray) -> list:
    """The plans in force, one after each tournament played; the last one is the season as played.

    values: the drawn result of every event of p. Only those of played events are read.
    """
    expected = p.events.points.to_numpy()
    start, end, _ = p.calendar()
    plan, played, history = milp(p), [], []
    history.append(plan)
    while len(played) < len(plan):
        played.append(p.route(plan)[len(played)])
        known = np.where(np.isin(np.arange(len(expected)), played), values, expected)
        gone = tuple(j for j in range(len(expected)) if j not in played and start[j] < end[played[-1]])
        plan = milp(replace(p, events=p.events.assign(points=known), must=tuple(played), forbidden=gone))
        assert plan is not None and p.route(plan)[:len(played)] == played
        history.append(plan)
    return history


def run(draws: int = DRAWS) -> pd.DataFrame:
    direct, qualifying = result_samples()
    rows = []
    for rank in RANKS:
        p = load_problem(rank, BUDGET)
        samples = samples_for(p, "31-60" if rank <= 60 else "61-100", direct, qualifying)
        rng = np.random.default_rng(0)
        values = np.column_stack([rng.choice(s, draws) for s in samples])
        fixed = milp(p)
        insured = milp(replace(p, base_slots=p.base_slots + 2))
        total = {"fixed": [], "insured": [], "replanned": []}
        changed = []
        for v in values:
            final = replan(p, v)[-1]
            assert not p.violations(final)  # checked against the plan of the start of the season
            total["fixed"].append(score(p, fixed, v))
            total["insured"].append(score(p, insured, v))
            total["replanned"].append(score(p, final, v))
            changed.append(set(final) != set(fixed))
        t = {k: np.array(x) for k, x in total.items()}
        row = {"rank": rank, "draws": draws, "plan_changed_share": round(float(np.mean(changed)), 2)}
        for k, x in t.items():
            row[f"mean_{k}"] = round(float(x.mean()), 1)
        for k in ("fixed", "insured"):
            d = t["replanned"] - t[k]  # same draws, so the difference is paired
            row[f"gain_vs_{k}"] = round(float(d.mean()), 1)
            row[f"gain_vs_{k}_se"] = round(float(d.std(ddof=1) / np.sqrt(draws)), 1)
            row[f"replanned_better_vs_{k}"] = round(float((d > 0).mean()), 2)
        rows.append(row)
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = run()
    out.to_csv(ROOT / "reports/exp_replanning.csv", index=False)
    print(out.T.to_string())
    print("-> reports/exp_replanning.csv")
