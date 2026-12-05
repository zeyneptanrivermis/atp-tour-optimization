import pandas as pd
import pytest

from src.evaluation import experiments
from src.evaluation.experiments import BASE_BUDGET, QUALIFYING_RANK, constant, jaccard, unsplit_points
from src.optimization import problem
from src.optimization.problem import LODGING_PER_WEEK, Problem, load_problem
from src.optimization.solvers import milp
from tests.test_solvers import at_home, events


def test_lp_relaxation_and_budget_price_by_hand():
    # one event costs one week of lodging; money for half of it buys half the points in the LP only
    p = Problem(events([at_home("a", 80, 1)]), budget=LODGING_PER_WEEK / 2)
    lp = milp(p, relax=True)
    assert lp["points"] == pytest.approx(40)
    assert lp["budget_price"] == pytest.approx(80 / LODGING_PER_WEEK)
    assert milp(p) == []


def test_lp_is_an_upper_bound_on_the_real_instance():
    p = load_problem(80, 60_000)
    assert milp(p, relax=True)["points"] >= p.points(milp(p)) - 1e-6


def test_constant_is_restored_and_jaccard():
    with constant("LODGING_PER_WEEK", 1.0):
        assert problem.LODGING_PER_WEEK == 1.0
    assert problem.LODGING_PER_WEEK == LODGING_PER_WEEK
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)


def test_unsplit_points_land_on_their_event_and_cap_qualifying():
    rows = pd.DataFrame({"key": ["b", "a", "c"], "qualifying": [False, True, True],
                         "qual_expected_points": [99.0, 50.0, 5.0]})
    flat = pd.Series({"a": 20.0, "b": 30.0, "c": 40.0})
    assert unsplit_points(rows, flat).tolist() == [30, 20, 5]


def test_the_qualifying_nights_check_uses_a_plan_with_qualifying():
    p = load_problem(QUALIFYING_RANK, BASE_BUDGET)
    assert p.events.qualifying.to_numpy()[milp(p)].any()


def test_tradeoff_curve_has_no_dominated_point(monkeypatch):
    monkeypatch.setattr(experiments, "RANKS", (80,))
    monkeypatch.setattr(experiments, "KM_STEPS", 6)
    curve = experiments.tradeoff().sort_values("km")
    assert len(curve) > 3 and curve.km.is_unique
    assert (curve.points.diff().dropna() > 0).all()  # flying further must buy something
    assert (curve.km <= curve.max_km + 1).all()
