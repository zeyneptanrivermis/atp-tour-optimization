"""What each tournament is worth to a plan: the best season without it, or with it forced in.

For a tournament in the best plan: the points lost if the player skips it. For one outside the plan: the
points and money it costs to add it. Both are one more exact MILP solve; nothing is estimated. A Grand
Slam the player can enter directly is required by assumption, so skipping it can even gain points: the
column `required` marks these rows, and the gain is what that assumption costs.
It is the discrete counterpart of the budget shadow price (see src.evaluation.experiments).

Run: python3 -m src.evaluation.tournament_values
"""
from dataclasses import replace

import pandas as pd

from src.optimization.problem import ROOT, Problem, load_problem
from src.optimization.solvers import milp


def tournament_values(p: Problem, plan: list) -> pd.DataFrame:
    """One row per event the player may enter. Changes are against `plan`, the best plan of p.

    points_change and cost_change are NaN when no season exists in that case (for example, the budget
    cannot pay for the added event).
    """
    base_points, base_cost, rows, required = p.points(plan), p.cost(plan), [], set(p.required)
    for i in range(len(p.events)):
        if not p.events.eligible.iat[i] or i in p.forbidden:
            continue
        inside = i in plan
        other = milp(replace(p, forbidden=p.forbidden + (i,)) if inside else replace(p, must=p.must + (i,)))
        e = p.events.iloc[i]
        rows.append({"tournament": e.key, "city": e.city, "category": e.category, "week": int(e.start_week),
                     "in_plan": inside, "required": i in required, "points": round(float(e.points), 1),
                     "points_change": float("nan") if other is None else round(p.points(other) - base_points, 1) + 0.0,
                     "cost_change": float("nan") if other is None else round(p.cost(other) - base_cost) + 0.0})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = load_problem(45, 60_000)
    out = tournament_values(p, milp(p))
    out.to_csv(ROOT / "reports/exp_tournament_values.csv", index=False)
    print(out.to_string(index=False))
    print("-> reports/exp_tournament_values.csv")
