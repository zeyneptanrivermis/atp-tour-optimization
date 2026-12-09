import random
from dataclasses import replace

import pandas as pd

from src.data.players import players_in_band
from src.optimization.problem import HOME, LODGING_PER_WEEK, Problem, load_problem, travel_cost
from src.optimization.solvers import anneal, cheapest, greedy, milp


def events(rows):
    cols = ["key", "points", "start_week", "n_weeks", "duration_weeks", "lat", "lon", "mandatory", "slam", "eligible"]
    return pd.DataFrame(rows, columns=cols)


def at_home(key, points, week, weeks=1, mandatory=False, eligible=True, slam=False):
    return [key, points, week, weeks, weeks, *HOME, mandatory, slam, eligible]


def test_five_events_by_hand():
    # all at home, so cost is lodging only; money for three event-weeks
    p = Problem(events([at_home("a", 50, 1), at_home("b", 60, 1), at_home("long", 90, 2, weeks=2),
                        at_home("d", 40, 4), at_home("closed", 999, 5, eligible=False)]),
                budget=3 * LODGING_PER_WEEK)
    # b + long = 150 beats b + d = 100 and a + long = 140; a and b share a week
    assert [p.events.key.iat[i] for i in milp(p)] == ["b", "long"]


def test_empty_plan_when_nothing_is_affordable():
    p = Problem(events([at_home("a", 50, 1)]), budget=0)
    assert milp(p) == [] and greedy(p) == [] and anneal(p) == []


def test_slam_is_played_even_when_something_else_pays_more():
    rows = [at_home("slam", 10, 1, slam=True, mandatory=True), at_home("rich", 100, 1)]
    p = Problem(events(rows), budget=LODGING_PER_WEEK)
    assert milp(p) == [0] and greedy(p) == [0]
    p.budget = 0
    assert milp(p) is None and greedy(p) is None and anneal(p) is None


def test_counting_and_fatigue():
    p = Problem(events([at_home(f"w{w}", 10, w) for w in range(1, 11)]), budget=1e9)
    plan = milp(p)
    assert len(plan) == 7 and not p.violations(plan)  # only 7 non-mandatory results count
    assert "fatigue" in p.violations([0, 1, 2, 3, 4])
    p.events.loc[9, ["mandatory", "eligible"]] = [True, False]
    assert p.other_slots == 8  # a mandatory event the player cannot enter frees a slot


def test_milp_matches_brute_force():
    rng = random.Random(1)
    for _ in range(40):
        rows = [[f"e{i}", rng.randint(1, 100), rng.randint(2, 9), n, n + (rng.random() < 0.2),
                 rng.uniform(-40, 55), rng.uniform(-100, 140), slam or rng.random() < 0.2, slam, rng.random() < 0.9]
                for i in range(9) for n in [rng.choice([1, 1, 2])] for slam in [rng.random() < 0.15]]
        table = events(rows).assign(qualifying=[rng.random() < 0.3 for _ in rows],
                                    extra_lodging=[rng.choice([0, 600]) for _ in rows])
        p = Problem(table, budget=rng.uniform(0, 60_000), max_weeks=rng.choice([2, 4]),
                    require_masters=rng.random() < 0.5, max_events=rng.choice([None, 4]),
                    max_km=rng.choice([None, 40_000]), max_zones=rng.choice([None, 5]))
        plans = ([i for i in range(9) if mask >> i & 1] for mask in range(2 ** 9))
        feasible = [p.points(s) for s in plans if not p.violations(s)]
        plan = milp(p)
        if not feasible:
            assert plan is None and greedy(p) is None and anneal(p) is None
            continue
        best = max(feasible)
        assert not p.violations(plan)
        assert p.points(plan) == best
        cheapest = min(p.cost(s) for s in ([i for i in range(9) if m >> i & 1] for m in range(2 ** 9))
                       if not p.violations(s) and p.points(s) == best)
        assert abs(p.cost(plan) - cheapest) < 0.01
        g = greedy(p)  # may miss a plan only if the required events themselves do not fit
        if g is None:
            assert p.violations(p.required)
            continue
        assert not p.violations(g) and p.points(g) <= best
        a = anneal(p)
        assert not p.violations(a) and p.points(a) == best  # small enough that SA always finds the optimum
        assert p.points(a) >= p.points(g)  # starts from greedy


def test_milp_matches_brute_force_when_counting_binds():
    rng = random.Random(2)
    for _ in range(5):
        rows = [at_home(f"e{i}", rng.randint(1, 100), i + 1, mandatory=i < 2) for i in range(12)]
        p = Problem(events(rows), budget=rng.uniform(15, 25) * LODGING_PER_WEEK, max_weeks=12)
        plans = ([i for i in range(12) if mask >> i & 1] for mask in range(2 ** 12))
        assert p.points(milp(p)) == max(p.points(s) for s in plans if not p.violations(s))
        assert len(milp(p)) <= 2 + 7 < 12


def test_milp_matches_brute_force_with_replacements():
    rng = random.Random(3)
    used = 0
    for _ in range(25):
        rows = [at_home(f"e{i}", rng.randint(1, 100), rng.randint(1, 14), mandatory=i < 4) for i in range(12)]
        table = events(rows).assign(category=["M1000"] * 4 + ["250"] * 8)
        p = Problem(table, budget=1e9, max_weeks=20, base_slots=rng.randint(1, 4))
        plans = ([i for i in range(12) if mask >> i & 1] for mask in range(2 ** 12))
        best = max(p.points(s) for s in plans if not p.violations(s))
        info = {}
        plan = milp(p, info=info)
        assert not p.violations(plan) and p.points(plan) == best
        assert abs(info["points"] - best) < 1e-6  # the solver counts what the rule counts
        used += int(p.as_other[plan].sum() > p.other_slots)
    assert used > 3  # the rule really is exercised


def test_later_500_replaces_a_masters_result_but_an_earlier_one_cannot():
    rows = [at_home("masters", 10, 5, mandatory=True)] + [at_home(f"w{w}", 20, w) for w in (1, 2, 3, 7, 8, 9, 11, 13)]
    p = Problem(events(rows).assign(category=["M1000"] + ["250"] * 8), budget=1e9, max_weeks=20)
    plan = milp(p)  # all eight 250s: seven take the slots, one that is later than the Masters replaces it
    assert len(plan) == 9 and not p.violations(plan) and p.points(plan) == 8 * 20
    early = p.events.assign(start_week=[12] + [1, 2, 3, 4, 5, 6, 7, 8])
    q = replace(p, events=early)  # no 250 after the Masters: only seven of them can count
    info = {}
    assert q.points(milp(q, info=info)) == info["points"] == 10 + 7 * 20
    assert q.points(list(range(9))) == 10 + 7 * 20  # the eighth 250 is played but does not count


def test_an_event_that_cannot_count_may_still_be_played_to_save_a_return_home():
    sydney = (-33.9, 151.2)
    rows = [["masters", 100, 1, 1, 1, *sydney, True, False, True], ["slam", 10, 5, 1, 1, *sydney, True, True, True],
            ["filler", 1, 3, 1, 1, *sydney, False, False, True], ["early", 80, 0, 1, 1, *HOME, False, False, True]]
    table = events(rows).assign(category=["M1000", "GS", "250", "250"])
    p = Problem(table, budget=15_875, base_slots=1, require_masters=True, max_weeks=10)
    info = {}
    plan = milp(p, info=info)  # without the filler the route flies home and no longer fits
    assert sorted(plan) == [0, 1, 2, 3] and p.points(plan) == info["points"] == 190


def test_at_most_three_masters_results_are_replaced():
    rows = [at_home(f"m{w}", 10, w, mandatory=True) for w in range(1, 5)] + [at_home(f"a{w}", 20, w) for w in range(5, 9)]
    p = Problem(events(rows).assign(category=["M1000"] * 4 + ["250"] * 4), budget=1e9, base_slots=0, max_weeks=20)
    info = {}
    plan = milp(p, info=info)
    assert p.points(plan) == info["points"] == 10 + 3 * 20
    assert p.points(list(range(8))) == 70


def test_scenario_limits():
    sydney, tokyo = (-33.9, 151.2), (35.7, 139.7)
    p = Problem(events([["a", 10, 1, 1, 1, *HOME, False, False, True], ["b", 20, 2, 1, 1, *sydney, False, False, True],
                        ["c", 5, 3, 1, 1, *tokyo, False, False, True]]), budget=1e9)
    assert sorted(milp(p)) == [0, 1, 2]
    assert sorted(milp(replace(p, max_events=2))) == [0, 1]
    assert milp(replace(p, max_km=0)) == [0] and replace(p, max_km=0).violations([1]) == ["distance"]
    # Madrid to Sydney is about 10 time zones: not in consecutive weeks
    lagged = replace(p, max_zones=3)
    assert sorted(milp(lagged)) == [1, 2] and "jetlag" in lagged.violations([0, 1])


def test_long_gap_means_flying_home_and_an_event_in_it_can_save_money():
    sydney = (-33.9, 151.2)
    rows = [["a", 10, 1, 1, 1, *sydney, True, True, True], ["b", 10, 5, 1, 1, *sydney, True, True, True],
            ["filler", 1, 3, 1, 1, *sydney, False, False, True]]
    p = Problem(events(rows), budget=1e9)
    round_trip = 2 * travel_cost(HOME, sydney)
    assert p.cost([0, 1]) == 2 * round_trip + 2 * LODGING_PER_WEEK  # three free weeks: home in between
    assert replace(p, home_gap=4).cost([0, 1]) == round_trip + 2 * LODGING_PER_WEEK
    assert p.cost([0, 1, 2]) == round_trip + 3 * LODGING_PER_WEEK < p.cost([0, 1])
    p.budget = p.cost([0, 1])
    assert sorted(milp(p)) == [0, 1, 2] and sorted(greedy(p)) == [0, 1, 2]
    assert sorted(cheapest(p)) == [0, 1, 2]
    p.budget = p.cost([0, 1, 2])  # only the longer season fits: greedy gives up, the exact solver does not
    assert greedy(p) is None and sorted(milp(p)) == [0, 1, 2]


def test_qualifying_takes_an_other_slot_and_is_not_required():
    rows = [at_home("slam", 10, 1, slam=True, mandatory=True), at_home("other", 10, 2)]
    p = Problem(events(rows).assign(qualifying=[True, False], extra_lodging=[500.0, 0.0]), budget=1e9)
    assert p.required == [] and p.other_slots == 8 and p.as_other.tolist() == [True, True]
    assert p.cost([0]) == LODGING_PER_WEEK + 500


def test_grand_slam_qualifying_adds_the_week_before():
    direct = load_problem(45, 0, via_qualifying=set()).events.set_index("key")
    via = load_problem(45, 0, via_qualifying={"Wimbledon", "Dubai"}).events.set_index("key")
    assert via.start_week["Wimbledon"] == direct.start_week["Wimbledon"] - 1
    assert via.duration_weeks["Wimbledon"] == direct.duration_weeks["Wimbledon"] + 1
    assert via.start_week["Dubai"] == direct.start_week["Dubai"] and via.extra_lodging["Dubai"] > 0
    assert via.points["Dubai"] == via.qual_expected_points["Dubai"] < direct.points["Dubai"]


def test_qualifying_is_never_worth_more_than_direct_entry():
    direct = load_problem(80, 0, via_qualifying=set()).events.set_index("key")
    via = load_problem(80, 0, via_qualifying=set(direct.index)).events.set_index("key")
    assert (direct.qual_expected_points > direct.points).any()  # the cap has something to do
    assert (via.points == direct[["points", "qual_expected_points"]].min(axis=1)).all()


def test_cheapest_of_the_equally_good_plans():
    far = ["far", 10, 1, 1, 1, -33.9, 151.2, False, False, True]
    p = Problem(events([far, at_home("near", 10, 1)]), budget=1e9)
    assert milp(p) == [1] and anneal(p) == [1]


def test_km_tie_break_takes_the_shortest_of_the_equally_good_plans():
    rng = random.Random(4)
    for _ in range(10):
        rows = [[f"e{i}", 10, i // 2 + 1, 1, 1, rng.uniform(-40, 55), rng.uniform(-100, 140), False, False, True]
                for i in range(8)]
        p = Problem(events(rows), budget=1e9, max_weeks=10)
        plans = [[i for i in range(8) if m >> i & 1] for m in range(2 ** 8)]
        best = max(p.points(s) for s in plans if not p.violations(s))
        shortest = min(p.km(s) for s in plans if not p.violations(s) and p.points(s) == best)
        assert abs(p.km(milp(p, tie="km")) - shortest) < 0.1


def test_greedy_skips_events_worth_nothing():
    p = Problem(events([at_home("nothing", 0, 1), at_home("some", 10, 2)]), budget=1e9)
    assert greedy(p) == [1]


def test_cincinnati_counts_two_weeks_of_fatigue():
    cincinnati = ["cincy", 10, 5, 1, 2, *HOME, False, False, True]  # blocks week 5, played in 4 and 5
    rows = [at_home("w2", 10, 2), at_home("w3", 10, 3), cincinnati, at_home("w6", 10, 6)]
    p = Problem(events(rows), budget=1e9)
    assert "fatigue" in p.violations([0, 1, 2, 3])
    assert len(milp(p)) == 3


def test_real_2025_instance():
    p = load_problem(45, 120_000)
    names = set(p.events.key[p.required])
    assert p.events.slam.sum() == 4 and p.events.mandatory.sum() == 12
    assert "Wimbledon" in names and "Paris Masters" not in names  # rank 45 misses the Paris cut-off
    assert p.other_slots == 8
    plan = milp(p)
    assert not p.violations(plan) and set(p.required) <= set(plan)


def test_study_players_exclude_commitment_players():
    band = players_in_band(31, 60)
    assert len(band) and band["rank"].between(31, 60).all()
    # ranks 1-60 minus the 30 commitment players: fails if the filter is dropped
    assert len(players_in_band(1, 60)) == 30


def test_forbidding_an_event_does_not_free_a_counting_slot_and_matches_brute_force():
    rng = random.Random(4)
    rows = [at_home(f"e{i}", rng.randint(1, 100), i + 1, mandatory=i < 3, eligible=True) for i in range(10)]
    p = Problem(events(rows), budget=1e9, max_weeks=12)
    assert replace(p, forbidden=(0,)).other_slots == p.other_slots  # eligible=False would raise it
    for _ in range(15):
        q = replace(p, forbidden=tuple(rng.sample(range(10), 2)), must=tuple(rng.sample(range(10), 1)),
                    budget=rng.uniform(5, 12) * LODGING_PER_WEEK)
        plans = ([i for i in range(10) if mask >> i & 1] for mask in range(2 ** 10))
        feasible = [q.points(s) for s in plans if not q.violations(s)]
        plan = milp(q)
        if not feasible:
            assert plan is None
            continue
        assert not q.violations(plan) and not set(plan) & set(q.forbidden) and q.points(plan) == max(feasible)
