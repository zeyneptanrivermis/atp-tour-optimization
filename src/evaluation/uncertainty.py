"""What a plan is worth when results are random and the player can get injured (Monte Carlo [metropolis1949]).

Plans are made with the expected points; here each tournament result is drawn from the 2022-2024 results
behind that mean, and the ATP counting rule is applied to the drawn season.

Two limits. Results are drawn independently, so good and bad form do not carry from one event to the next
and the spread (p10 to p90) is probably too narrow. Qualifying draws are not capped at direct entry as the
planning value is, so for plans with qualifying the simulated mean and the planned points differ.

Run: python3 -m src.evaluation.uncertainty
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from src.features.expected_points import HISTORY, build, load, load_qualifying, qualifying_expected
from src.optimization.problem import ROOT, Problem, counted, load_problem
from src.optimization.solvers import milp

DRAWS = 2000
BUDGET = 60_000
RANKS = (45, 80)
# ASSUMPTIONS, not data: chance per week played of getting injured, and how long it lasts. No injury model is
# estimated: see src.evaluation.diagnostics for retirements against weeks played in a row.
INJURY_PER_WEEK = (0.0, 0.02, 0.05)
WEEKS_OUT = 3
EXTRA_EVENTS = (0, 2, 4)  # events planned beyond the counting limit, as insurance


def result_samples() -> tuple:
    """({(key, band): points}, {key: points through qualifying}) from 2022-2024."""
    tournaments = pd.read_csv(ROOT / "data/processed/tournaments.csv")
    history = pd.concat([load(y) for y in HISTORY])
    direct, qualifying = {}, {}
    build(tournaments, history, samples=direct)
    qualifying_expected(tournaments, history, pd.concat([load_qualifying(y) for y in HISTORY]), samples=qualifying)
    return direct, qualifying


def simulate(p: Problem, plan: list, samples: list, injury: float = 0.0, draws: int = DRAWS,
             seed: int = 0) -> np.ndarray:
    """Counted points of the plan in each simulated season. samples: one array per event of p.

    Every event and week is drawn whether the plan uses it or not, so plans compared with the same seed
    meet the same luck. An injured player scores nothing and the route stays as planned.
    """
    rng = np.random.default_rng(seed)
    value = np.column_stack([rng.choice(s, draws) for s in samples])
    start, end, first = p.calendar()
    weeks = int(end.max()) + 1
    starts_now = rng.random((draws, weeks)) < injury
    played = np.zeros(weeks, dtype=bool)
    for i in plan:
        played[first[i]:end[i]] = True
    starts_now &= played  # an injury happens while competing, so more weeks played means more risk
    out = np.zeros((draws, weeks), dtype=bool)
    for k in range(WEEKS_OUT):
        out[:, k:] |= starts_now[:, :weeks - k]
    for i in plan:
        value[out[:, first[i]:end[i]].any(axis=1), i] = 0.0
    as_other, slots = p.as_other, p.other_slots
    swap = (p.replaceable, p.replacer, start, end)
    return np.array([counted(plan, v, as_other, slots, swap) for v in value])


def samples_for(p: Problem, band: str, direct: dict, qualifying: dict) -> list:
    return [qualifying[k] if q else direct[k, band] for k, q in zip(p.events.key, p.events.qualifying)]


def run() -> pd.DataFrame:
    direct, qualifying = result_samples()
    rows = []
    for rank in RANKS:
        p = load_problem(rank, BUDGET)
        samples = samples_for(p, "31-60" if rank <= 60 else "61-100", direct, qualifying)
        for extra in EXTRA_EVENTS:
            # planned as if more results counted, then scored with the real limit
            plan = milp(replace(p, base_slots=p.base_slots + extra))
            for injury in INJURY_PER_WEEK:
                total = simulate(p, plan, samples, injury)
                low, high = np.percentile(total, [10, 90])
                rows.append({"rank": rank, "extra_slots_planned": extra, "injury_per_week": injury,
                             "events": len(plan), "cost": round(p.cost(plan)),
                             "mean": round(total.mean(), 1), "p10": round(low, 1), "p90": round(high, 1)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = run()
    out.to_csv(ROOT / "reports/exp_uncertainty.csv", index=False)
    print(out.to_string(index=False))
    print("-> reports/exp_uncertainty.csv")
