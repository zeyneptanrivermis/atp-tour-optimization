import numpy as np
import pandas as pd

from src.evaluation.season_2025 import (counted, drop_unplayed_main_weeks, group_means, longest_run, as_played,
                                        real_counting, real_score, Season)
from src.optimization.problem import HOME, LODGING_PER_WEEK, ROOT, Problem, travel_cost
from tests.test_solvers import at_home, events


def problem(rows):
    cols = ["key", "start_week", "n_weeks", "duration_weeks", "lat", "lon", "mandatory", "eligible"]
    return Problem(pd.DataFrame(rows, columns=cols), budget=0)


def test_counted_takes_all_mandatory_and_only_the_best_others():
    value = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    other = [False] + [True] * 9
    assert counted(list(range(10)), value, other, 7) == 1 + sum([90, 80, 70, 60, 50, 40, 30])


def test_real_season_counting_rule():
    # mandatory: in main draw without direct entry / not in it, no direct entry / direct entry, skipped
    mandatory = np.array([True, True, True, False])
    other, slots = real_counting(mandatory, in_main=np.array([True, False, False, True]),
                                 direct=np.array([False, False, True, True]))
    assert other.tolist() == [False, True, True, True]  # a main-draw result must count, with no extra slot
    assert slots == 8  # only the second event adds one


def test_yardstick_by_hand():
    keys = pd.read_csv(ROOT / "data/processed/tournaments.csv").key
    m56 = ["Monte Carlo Masters", "Paris Masters"]

    def row(key, rank, result="F", entry=None, no_points=False):
        return {"key": key, "rank": rank, "result": result, "entry": entry, "no_points": no_points}

    main = [row(k, rank) for k in keys for rank in (45, 80) for _ in range(10) if not (k in m56 and rank == 80)]
    main += [row("Wimbledon", 45, "W", entry="Q"),  # came through qualifying: not a direct entry
             row("Wimbledon", 45, "R128", entry="WC", no_points=True),  # wild card out first: 0
             row("Paris Masters", 80, "W")]
    outcomes = [{"key": k, "rank": 80, "qualified": False, "last_round_loss": True,
                 "second_round_loss": False, "rounds_advanced": np.nan} for k in keys for _ in range(10)]
    g = group_means(pd.DataFrame(main), pd.DataFrame(outcomes)).set_index(["band", "route", "group"])

    slam = g.loc[("31-60", "direct", "GS")]
    assert slam.n_2025 == 41 and slam.mean_2025 == round(40 * 1300 / 41, 2)  # F = 1300, plus the zero
    assert g.loc[("31-60", "qualifying", "GS")].mean_2025 == 16  # last-round loss
    thin = g.loc[("61-100", "direct", "M56")]  # one result in this band: both bands are pooled
    assert thin.pooled == "bands" and thin.n_2025 == 21 and thin.mean_2025 == round((20 * 650 + 1000) / 21, 2)


def test_real_route_is_priced_at_the_city_the_event_moved_to():
    athens, belgrade = (37.98, 23.73), (44.79, 20.45)
    p = problem([["Belgrade", 1, 1, 1, *belgrade, False, True]])
    cities = pd.DataFrame({"lat": [athens[0], 50.85], "lon": [athens[1], 4.35]}, index=["Athens", "Brussels"])
    assert as_played(p, cities).cost([0]) == 2 * travel_cost(HOME, athens) + LODGING_PER_WEEK
    assert p.events.lat.iat[0] == belgrade[0]  # the model's own table is untouched


def test_losing_in_qualifying_does_not_pay_for_the_main_draw():
    p = problem([["slam", 2, 3, 3, *HOME, True, True], ["other", 3, 1, 1, *HOME, False, True],
                 ["got_in", 8, 1, 1, *HOME, False, True]])
    p.events = p.events.assign(slam=[True, False, False], qualifying=True, extra_lodging=[0.0, 500.0, 500.0])
    q = drop_unplayed_main_weeks(p, in_main=np.array([False, False, True]))
    assert q.cost([0, 1, 2]) == LODGING_PER_WEEK * (1 + 0 + 1) + 1000
    assert longest_run(q, [0, 1]) == 2  # weeks 2 and 3 were both played


def test_yardstick_split_can_be_switched_off():
    expected = pd.read_csv(ROOT / "data/processed/expected_points.csv")
    strong = set(expected[(expected.band == "31-60") & (expected.group == "500-strong")].key)
    keys = pd.read_csv(ROOT / "data/processed/tournaments.csv").key
    main = pd.DataFrame([{"key": k, "rank": rank, "result": "W" if k in strong else "F", "entry": None,
                          "no_points": False} for k in keys for rank in (45, 80) for _ in range(10)])
    outcomes = pd.DataFrame([{"key": k, "rank": 80, "qualified": False, "last_round_loss": True,
                              "second_round_loss": False, "rounds_advanced": np.nan} for k in keys for _ in range(10)])
    means = [group_means(main, outcomes, split).set_index(["band", "route", "group"]).mean_2025
             for split in (True, False)]
    both = [("31-60", "direct", g) for g in ("500-strong", "500-weak")]
    assert means[0][both[0]] == 500 and means[0][both[1]] == 330
    assert 330 < means[1][both[0]] == means[1][both[1]] < 500


def test_longest_run_of_weeks():
    p = problem([[str(w), w, 1, 1, *HOME, False, True] for w in (1, 2, 3, 5, 6)])
    assert longest_run(p, [0, 1, 2, 3, 4]) == 3 and longest_run(p, []) == 0


def test_failed_qualifier_played_the_first_week_of_a_two_week_event():
    p = problem([["masters", 10, 2, 2, *HOME, True, True], ["cincy", 33, 1, 2, *HOME, True, True]])
    p.events = p.events.assign(slam=False, qualifying=True, extra_lodging=500.0)
    q = drop_unplayed_main_weeks(p, in_main=np.array([False, False]))
    assert list(q.played_weeks(0)) == [10] and list(q.played_weeks(1)) == [32]
    assert q.cost([0, 1]) == 1000


def test_real_score_replaces_a_masters_result_with_a_later_one():
    rows = [at_home("masters", 0, 1, mandatory=True), at_home("later", 0, 2)]
    p = Problem(events(rows).assign(category=["M1000", "250"]), budget=1e9)
    season = Season(p, [0, 1], 0.0, np.array([False, True]), 0, None, None)
    assert real_score(season, np.array([10.0, 30.0])) == 30


def test_tournament_values_are_plan_changes_and_never_gains():
    from src.evaluation.tournament_values import tournament_values
    from src.optimization.problem import load_problem
    from src.optimization.solvers import milp
    p = load_problem(45, 60_000)
    plan = milp(p)
    v = tournament_values(p, plan)
    assert len(v) == p.events.eligible.sum() and set(v[v.in_plan].tournament) == set(p.events.key[plan])
    # the plan is optimal under its requirements, so only dropping a required event can add points
    assert (v[~v.required].points_change.dropna() <= 1e-6).all() and v.required.sum() == 4
    assert v.points_change.isna().sum() < len(v)


def test_replanning_uses_only_results_already_played_and_keeps_every_rule():
    from src.evaluation.replanning import replan
    from src.optimization.problem import load_problem
    from src.optimization.solvers import milp
    p = load_problem(45, 60_000)
    expected = p.events.points.to_numpy()
    first = milp(p)
    assert p.points(replan(p, expected)[-1]) == p.points(first)  # no surprise, no reason to change
    from dataclasses import replace
    from src.evaluation.replanning import score
    insured = milp(replace(p, base_slots=p.base_slots + 2))
    assert score(p, replan(p, expected, extra=2)[-1], expected) == score(p, insured, expected)  # scored by the real rule
    rng = np.random.default_rng(5)
    a = rng.uniform(0, 80, len(expected))
    b = a.copy()
    b[[i for i in range(len(expected)) if i != first[0]]] = rng.uniform(0, 80, len(expected) - 1)
    ha, hb = replan(p, a), replan(p, b)
    assert ha[1] == hb[1]  # after one tournament, only that tournament's result may matter
    assert all(not p.violations(plan) for plan in ha + hb)  # budget, rest, counting, as of the start of the season
