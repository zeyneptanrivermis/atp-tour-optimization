import numpy as np

from src.evaluation.uncertainty import simulate
from src.optimization.problem import HOME, Problem
from tests.test_solvers import at_home, events


def test_simulated_season():
    p = Problem(events([at_home(f"w{w}", 0, w) for w in range(1, 10)]), budget=1e9)
    samples = [np.array([10.0])] * 9
    assert (simulate(p, list(range(9)), samples, draws=5) == 70).all()  # only 7 results count
    assert (simulate(p, list(range(9)), samples, injury=1.0, draws=5) == 0).all()
    hurt = simulate(p, list(range(7)), samples, injury=0.1, draws=500)
    insured = simulate(p, list(range(9)), samples, injury=0.1, draws=500)
    assert hurt.mean() < 70 and insured.mean() > hurt.mean()


def test_injury_lasts_three_weeks_and_starts_only_in_a_week_played():
    p = Problem(events([at_home("w1", 0, 1), at_home("w3", 0, 3)]), budget=1e9)
    total = simulate(p, [0, 1], [np.array([10.0])] * 2, injury=0.5, draws=40_000)
    # w1 is played half of the time; w3 needs no injury in week 1 (it lasts until week 3) nor in week 3.
    # Week 2 is free, so nothing can start there.
    assert abs(total.mean() - 10 * (0.5 + 0.25)) < 0.15


def test_simulation_applies_the_masters_replacement():
    rows = [at_home("masters", 0, 1, mandatory=True), at_home("later", 0, 2)]
    p = Problem(events(rows).assign(category=["M1000", "250"]), budget=1e9, base_slots=0)
    assert (simulate(p, [0, 1], [np.array([10.0]), np.array([30.0])], draws=3) == 30).all()
