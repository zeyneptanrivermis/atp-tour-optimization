"""Compare model plans with what players actually played in 2025 (roadmap section 9).

Both are scored with the same yardstick: the 2025 average points of the event's group, for the player's
ranking band. The model gets the player's home and exactly the money the real route costs under the same
cost model. This does not claim what a player would have scored by following the plan.

Run: python3 -m src.evaluation.season_2025
"""
from dataclasses import replace
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.data.players import players_in_band
from src.features.expected_points import (BANDS, group_of, load, load_qualifying, main_draw_points,
                                          qualifying_family, qualifying_outcomes, qualifying_points,
                                          results, with_group)
from src.optimization.problem import (BASE_SLOTS, HOME_GAP_WEEKS, LODGING_PER_WEEK, MAX_CONSECUTIVE_WEEKS, ROOT,
                                      Problem, counted, load_problem)
from src.optimization.solvers import milp

# below this many 2025 results a yardstick mean is pooled (see group_means)
MIN_YARDSTICK = 10
# events that moved after the pre-season calendar was published: calendar name -> 2025 results name
MOVED = {"Antwerp": "Brussels", "Belgrade": "Athens"}


def played_2025() -> tuple:
    """2025 main-draw results and qualifying outcomes, each with the calendar key of the event."""
    res = with_group(results(load(2025)))
    outcomes = qualifying_outcomes(load_qualifying(2025), res)
    keys = pd.read_csv(ROOT / "data/processed/tournaments.csv").key
    names = {MOVED.get(k, k).lower(): k for k in keys}
    assert set(res.event) <= set(names), f"2025 events missing from the calendar: {set(res.event) - set(names)}"
    return res.assign(key=res.event.map(names)), outcomes.assign(key=outcomes.event.map(names))


def group_means(main: pd.DataFrame, outcomes: pd.DataFrame, split: bool = True) -> pd.DataFrame:
    """Per band, route and group: the 2022-2024 expectation used for planning and the 2025 average."""
    points = pd.read_csv(ROOT / "data/manual/points_2025.csv", index_col="table")
    t = pd.read_csv(ROOT / "data/processed/tournaments.csv").set_index("key")
    expected = pd.read_csv(ROOT / "data/processed/expected_points.csv")
    table = {k: group_of(t.category[k], t.draw_size[k]) for k in t.index}  # 2025 points table per event
    direct = main[~main.entry.isin(["Q", "LL"])]
    direct = direct.assign(table=direct.key.map(table))
    direct["earned"] = pd.concat([main_draw_points(d, points.loc[g]) for g, d in direct.groupby("table")])
    qual = outcomes[outcomes["rank"].between(31, 100)]  # pooled over the bands, as in planning
    qual = qual.assign(table=qual.key.map(table))
    qual["earned"] = pd.concat([qualifying_points(d, g) for g, d in qual.groupby("table")])
    out = []
    for band, (lo, hi) in BANDS.items():
        for label, same in expected[expected.band == band].groupby("group"):
            own = table[same.key.iat[0]]
            keys = same.key if split else [k for k in table if table[k] == own]
            rows = direct[direct.key.isin(keys)]
            sample, pooled = rows[rows["rank"].between(lo, hi)], ""
            if len(sample) < MIN_YARDSTICK:
                sample, pooled = rows[rows["rank"].between(31, 100)], "bands"
            entries = [("direct", same.expected_points, sample.earned, pooled)]
            sample, pooled = qual[qual.table == own], ""
            earned = sample.earned
            if len(sample) < MIN_YARDSTICK:  # already both bands: pool the category family instead
                earned, pooled = qualifying_points(qual[qual.table.isin(qualifying_family(own))], own), "family"
            entries.append(("qualifying", same.qual_expected_points, earned, pooled))
            for route, then, earned, pooled in entries:
                assert len(earned) >= MIN_YARDSTICK, (band, label, route, len(earned))
                out.append({"band": band, "route": route, "group": label,
                            "expected_2022_2024": round(then.mean(), 2), "mean_2025": round(earned.mean(), 2),
                            "n_2025": len(earned), "pooled": pooled})
    return pd.DataFrame(out)


def real_counting(mandatory, in_main, direct) -> tuple:
    """Rulebook 9.03.B for a season that was played, as (other, slots) for counted().

    A mandatory event whose main draw the player was in (any way) counts as mandatory. One where the
    player was neither in the main draw nor a direct acceptance adds an "other" slot.
    """
    return ~(mandatory & in_main), BASE_SLOTS + int((mandatory & ~in_main & ~direct).sum())


def swap(p: Problem, other) -> tuple:
    """The replacement rule's arrays for counted(). other: which results need a slot."""
    start, end, _ = p.calendar()
    category = p.events.category.to_numpy()
    replaceable = p.events.mandatory.to_numpy() & (category == "M1000") & ~other
    return replaceable, np.isin(category, ("500", "250")) & other, start, end


def as_played(p: Problem, cities: pd.DataFrame) -> Problem:
    """Moved events are placed in the city they moved to."""
    events = p.events.copy()
    for old, new in MOVED.items():
        events.loc[events.key == old, ["lat", "lon"]] = cities.loc[new, ["lat", "lon"]].to_numpy()
    return replace(p, events=events)


def drop_unplayed_main_weeks(p: Problem, in_main) -> Problem:
    """Real schedules only: someone who lost in qualifying did not stay for the main draw.

    They pay the Grand Slam qualifying week, or just the two qualifying nights elsewhere. The model still
    pays in full for every qualifying entry, since it cannot know the outcome.
    """
    failed = p.events.qualifying.to_numpy() & ~in_main
    events = p.events.copy()
    # one week, the first of the event, was still played (fatigue); Cincinnati's is the week before its start
    events.loc[failed, "start_week"] = (events.start_week + events.n_weeks - events.duration_weeks)[failed]
    events.loc[failed, ["n_weeks", "duration_weeks"]] = 1
    # outside the Slams only the qualifying nights are paid, so that week's lodging is taken back
    events.loc[failed & ~events.slam.to_numpy(), "extra_lodging"] -= LODGING_PER_WEEK
    return replace(p, events=events)


def longest_run(p: Problem, plan: list) -> int:
    """Most consecutive weeks played."""
    weeks, best, run, last = sorted({w for i in plan for w in p.played_weeks(i)}), 0, 0, None
    for w in weeks:
        run = run + 1 if last == w - 1 else 1
        best, last = max(best, run), w
    return best


class Season(NamedTuple):
    """One player's 2025 as played."""
    problem: Problem
    events: list  # indices into problem.events
    budget: float  # what the season cost
    other: np.ndarray  # with slots: the counting rule for counted(), see real_counting
    slots: int
    in_main: np.ndarray  # per event: the player was in the main draw
    direct: pd.Series  # per key: the season-start ranking made the cut-off


def real_score(season: Season, value) -> float:
    """Counted points of a season as played, under a yardstick (one value per event)."""
    return counted(season.events, value, season.other, season.slots, swap(season.problem, season.other))


def actual_season(player, home: tuple, main: pd.DataFrame, outcomes: pd.DataFrame, cities: pd.DataFrame,
                  home_gap: int = HOME_GAP_WEEKS) -> Season:
    """What one player played in 2025."""
    in_qualifying = set(outcomes.key[outcomes.player == player.player_id])
    keys = set(main.key[main.player == player.player_id]) | in_qualifying
    actual = load_problem(player.rank, float("inf"), via_qualifying=in_qualifying, home=home, home_gap=home_gap)
    real = [i for i, k in enumerate(actual.events.key) if k in keys]
    in_main = actual.events.key.isin(main.key[main.player == player.player_id]).to_numpy()
    actual = as_played(drop_unplayed_main_weeks(actual, in_main), cities)
    direct = load_problem(player.rank, 0, via_qualifying=set()).events.set_index("key").eligible
    accepted = direct[actual.events.key].to_numpy() & ~actual.events.qualifying.to_numpy()
    other, slots = real_counting(actual.events.mandatory.to_numpy(), in_main, accepted)
    return Season(actual, real, actual.cost(real), other, slots, in_main, direct)


def homes() -> tuple:
    """(city coordinates, a function: player id -> (country, home)). Home is the capital of the country."""
    cities = pd.read_csv(ROOT / "data/manual/cities.csv").set_index("city")
    capitals = pd.read_csv(ROOT / "data/manual/capitals.csv").set_index("ioc").city
    ioc = pd.read_csv(ROOT / "data/raw/sackmann/atp/atp_players.csv", low_memory=False).set_index("player_id").ioc
    return cities, lambda player_id: (ioc[player_id], tuple(cities.loc[capitals[ioc[player_id]], ["lat", "lon"]]))


def evaluate(qualifying: bool = True, split: bool = True, home_gap: int = HOME_GAP_WEEKS) -> tuple:
    """qualifying=False: the model may only use direct entry (the real schedules are unchanged).
    split=False: yardstick without the strong/weak field split.
    home_gap=None: nobody flies home between events, neither on the real schedules nor in the model."""
    main, outcomes = played_2025()
    groups = group_means(main, outcomes, split)
    cities, home_of = homes()
    expected = pd.read_csv(ROOT / "data/processed/expected_points.csv")
    rows = []
    for band, (lo, hi) in BANDS.items():
        means = groups[groups.band == band].set_index(["route", "group"]).mean_2025
        label = expected[expected.band == band].set_index("key").group

        def yardstick(p):  # 2025 average of the event's group for the way this player enters it
            route = ["qualifying" if q else "direct" for q in p.events.qualifying]
            return means.loc[list(zip(route, label[p.events.key]))].to_numpy()

        for player in players_in_band(lo, hi).itertuples():
            country, home = home_of(player.player_id)
            season = actual_season(player, home, main, outcomes, cities, home_gap)
            actual, real, budget, _, _, in_main, direct = season
            row = {"band": band, "player_id": player.player_id, "name": f"{player.name_first} {player.name_last}",
                   "rank": player.rank, "ioc": country, "budget": round(budget),
                   "real_events": len(real), "real_qualifying": int(actual.events.qualifying.to_numpy().sum()),
                   "real_km": round(actual.km(real)),
                   "real_above_cutoff": int((~direct[actual.events.key[real]]).sum()),
                   "real_longest_run": longest_run(actual, real),
                   "real_main_slams": int((in_main & actual.events.slam.to_numpy()).sum()),
                   "real_score": round(real_score(season, yardstick(actual)), 1)}
            p = load_problem(player.rank, budget, via_qualifying=None if qualifying else set(), home=home,
                             home_gap=home_gap)
            plan = milp(p)  # None: the budget does not even cover the Grand Slams the model requires
            if plan is not None:
                assert not p.violations(plan), p.violations(plan)
                free = replace(p, budget=float("inf"))
                row |= {"budget_binds": bool(free.points(milp(free)) > p.points(plan) + 1e-6),
                        "model_events": len(plan), "model_qualifying": int(p.events.qualifying.to_numpy()[plan].sum()),
                        "model_cost": round(p.cost(plan)), "model_expected": round(p.points(plan), 1),
                        "model_km": round(p.km(plan)),
                        "model_score": round(counted(plan, yardstick(p), p.as_other, p.other_slots,
                                                     swap(p, p.as_other)), 1)}
            rows.append(row)
    return pd.DataFrame(rows), groups


def summarise(players: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Per band: medians over players with a model plan, and how well the group means carried over to 2025."""
    out = {}
    for band, all_ in players.groupby("band"):
        d = all_.dropna(subset=["model_score"])
        per_real, per_model = 1000 * d.real_score / d.budget, 1000 * d.model_score / d.model_cost
        slams = d.real_main_slams.eq(4)
        g = groups[(groups.band == band) & groups.route.eq("direct")]
        off = (g.mean_2025 - g.expected_2022_2024).abs() / g.expected_2022_2024
        out[band] = {"players": len(all_), "no_model_plan": len(all_) - len(d), "budget": d.budget.median(),
                     "real_above_cutoff_pct": 100 * all_.real_above_cutoff.sum() / all_.real_events.sum(),
                     "real_events": d.real_events.median(), "model_events": d.model_events.median(),
                     "real_km": d.real_km.median(), "model_km": d.model_km.median(),
                     "real_qualifying": d.real_qualifying.median(), "model_qualifying": d.model_qualifying.median(),
                     "real_over_L": int((d.real_longest_run > MAX_CONSECUTIVE_WEEKS).sum()),
                     "real_score": d.real_score.median(), "model_score": d.model_score.median(),
                     "model_expected": d.model_expected.median(),
                     "model_higher_score": int((d.model_score > d.real_score).sum()),
                     "real_per_1000usd": per_real.median(), "model_per_1000usd": per_model.median(),
                     "model_higher_per_usd": int((per_model > per_real).sum()),
                     "budget_binds": int(d.budget_binds.sum()),
                     "all_four_slams_players": int(slams.sum()),
                     "all_four_slams_model_higher": int((d.model_score > d.real_score)[slams].sum()),
                     "fewer_slams_model_higher": int((d.model_score > d.real_score)[~slams].sum()),
                     "group_median_abs_change_pct": 100 * off.median(),
                     # Spearman rank correlation [spearman1904]
                     "group_spearman": g[["expected_2022_2024", "mean_2025"]].rank().corr().iat[0, 1]}
    return pd.DataFrame(out).round(2)


if __name__ == "__main__":
    players, groups = evaluate()
    players = players.astype({c: "Int64" for c in ("model_events", "model_qualifying", "model_cost", "model_km")})
    players.to_csv(ROOT / "reports/evaluation_players.csv", index=False)
    groups.to_csv(ROOT / "reports/evaluation_groups.csv", index=False)
    print(groups.to_string(index=False))
    summaries = {"base": summarise(players, groups),
                 "no_qualifying": summarise(*evaluate(qualifying=False)),
                 "no_strength_split": summarise(*evaluate(split=False)),
                 "no_home_return": summarise(*evaluate(home_gap=None))}
    # these two compare planning groups with 2025 groups; without the split on one side only they are meaningless
    summaries["no_strength_split"].loc[["group_median_abs_change_pct", "group_spearman"]] = float("nan")
    summary = pd.concat(summaries, names=["variant", "measure"])
    summary.to_csv(ROOT / "reports/evaluation_summary.csv")
    print(summary.to_string())
    print("-> reports/evaluation_players.csv, evaluation_groups.csv, evaluation_summary.csv")
