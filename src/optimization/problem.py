"""The tournament-route problem: data, route cost and an independent feasibility check.

A plan is just a set of tournament indices: events cannot overlap, so the route is their date order.
"""
from dataclasses import dataclass
from itertools import combinations
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# ASSUMPTIONS, not data (player plus coach, USD). Varied in the sensitivity experiments.
TRAVEL_FIXED = 400.0
TRAVEL_PER_KM = 0.20
LODGING_PER_WEEK = 2000.0
MAX_CONSECUTIVE_WEEKS = 4
# with this many free weeks between two events the player flies home and out again
HOME_GAP_WEEKS = 3
# entering through qualifying: a Slam adds a whole week, any other event a weekend
QUALIFYING_NIGHTS = 2
HOME = (40.42, -3.70)  # Madrid
BASE_SLOTS = 7  # rulebook 9.03.B
MAX_REPLACED = 3  # mandatory Masters results a later 500 / 250 result may replace (9.03.B)


def distance_km(a, b) -> float:
    """Great-circle (haversine) distance between two (lat, lon) points [robusto1957]."""
    (la1, lo1), (la2, lo2) = [(radians(x), radians(y)) for x, y in (a, b)]
    h = sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * asin(sqrt(min(1.0, h)))


def zones_between(lon_a: float, lon_b: float) -> float:
    """ASSUMPTION: time zones apart, read off the longitudes (15 degrees each)."""
    d = abs(lon_a - lon_b) % 360
    return min(d, 360 - d) / 15


def favour_surface(events: pd.DataFrame, surface: str, factor: float) -> pd.DataFrame:
    """ASSUMPTION, a user input: this player earns `factor` times the band average on one surface.

    Not estimated: see src.evaluation.diagnostics, the surface edge shows no clear carry-over to the next year.
    """
    return events.assign(points=np.where(events.surface == surface, events.points * factor, events.points))


def _fits(ends: list, starts: list) -> bool:
    """Can every replacing start be paired with its own, earlier ending, replaced event? ends sorted."""
    return all(e <= s for e, s in zip(ends, sorted(starts)))


def counted(plan: list, value, other, slots: int, swap: tuple = None) -> float:
    """Ranking total of the played events, rulebook 9.03.B.

    Every result that is not "other", plus the best `slots` of the others. swap = (replaceable, replacer,
    start, end), arrays like value: up to MAX_REPLACED replaceable results may give way to a replacer
    that starts after they end, and that replacer then needs no slot.
    """
    others = [i for i in plan if other[i]]
    fixed = float(sum(value[i] for i in plan if not other[i]))
    best = fixed + float(sum(sorted((value[i] for i in others), reverse=True)[:slots]))
    if swap is None or len(others) <= slots:  # nothing is left out, so replacing cannot gain
        return best
    replaceable, replacer, start, end = swap
    masters = [i for i in plan if replaceable[i]]
    candidates = sorted((i for i in others if replacer[i]), key=lambda i: -value[i])
    for k in range(1, min(MAX_REPLACED, len(masters)) + 1):
        for dropped in combinations(masters, k):
            ends, extra = sorted(end[i] for i in dropped), []
            for j in candidates:
                if len(extra) < k and _fits(ends, [start[x] for x in extra + [j]]):
                    extra.append(j)
            rest = sorted((value[i] for i in others if i not in extra), reverse=True)[:slots]
            total = fixed + sum(value[j] for j in extra) - sum(value[i] for i in dropped) + sum(rest)
            best = max(best, float(total))
    return best


def travel_cost(a, b) -> float:
    if tuple(a) == tuple(b):
        return 0.0  # same city; a distance threshold would break the triangle inequality
    return TRAVEL_FIXED + TRAVEL_PER_KM * distance_km(a, b)


@dataclass
class Problem:
    # key, points, start_week, n_weeks, duration_weeks, lat, lon, mandatory, slam, eligible
    # optional: qualifying (entry only through qualifying), extra_lodging (USD)
    events: pd.DataFrame
    budget: float
    home: tuple = HOME
    max_weeks: int = MAX_CONSECUTIVE_WEEKS
    require_masters: bool = False  # True: mandatory Masters are required too (experiment scenario)
    base_slots: int = BASE_SLOTS  # raised only in the synthetic scaling instances
    home_gap: int = HOME_GAP_WEEKS  # None: never flies home between events
    # scenario limits, None: no limit
    max_events: int = None
    max_km: float = None
    max_zones: float = None  # jet lag: time zones that may be crossed between back-to-back events
    # what-if choices, event indices. forbidden leaves `eligible` alone, because other_slots reads it:
    # an event the player skips by choice must not free a counting slot
    must: tuple = ()  # played, besides the required events
    forbidden: tuple = ()  # not played

    def __post_init__(self):
        for column, default in (("qualifying", False), ("extra_lodging", 0.0), ("category", "")):
            if column not in self.events:
                self.events = self.events.assign(**{column: default})

    @property
    def other_slots(self) -> int:
        """Countable "other" results: 7, plus one per mandatory event without direct entry (9.03.B)."""
        not_direct = ~self.events.eligible.to_numpy() | self.events.qualifying.to_numpy()
        return self.base_slots + int((self.events.mandatory.to_numpy() & not_direct).sum())

    @property
    def as_other(self) -> np.ndarray:
        """Events whose result takes an "other" slot.

        shortcut: a mandatory event entered through qualifying is always counted here; by the rulebook it
        counts as mandatory if the player gets in. Revisit if qualifying outcomes are simulated.
        """
        return ~self.events.mandatory.to_numpy() | self.events.qualifying.to_numpy()

    @property
    def replaceable(self) -> np.ndarray:
        """Mandatory Masters 1000 results counted as mandatory."""
        return self.events.mandatory.to_numpy() & (self.events.category.to_numpy() == "M1000") & ~self.as_other

    @property
    def replacer(self) -> np.ndarray:
        return np.isin(self.events.category.to_numpy(), ("500", "250")) & self.as_other

    def jetlag(self, i, j) -> bool:
        """Is j too far east or west of i to be played in the very next week?"""
        if self.max_zones is None:
            return False
        _, end, first = self.calendar()
        return first[j] <= end[i] and zones_between(self.events.lon.iat[i], self.events.lon.iat[j]) > self.max_zones

    def place(self, i):
        return (self.events.lat.iat[i], self.events.lon.iat[i])

    def lodging(self, i) -> float:
        return LODGING_PER_WEEK * self.events.duration_weeks.iat[i] + self.events.extra_lodging.iat[i]

    def calendar(self):
        """The one place the week rules live: start, end (exclusive) and first played week, per event.

        Cincinnati blocks one week but is played over two, so its first played week is before its start.
        """
        start = self.events.start_week.to_numpy()
        end = start + self.events.n_weeks.to_numpy()
        return start, end, end - self.events.duration_weeks.to_numpy()

    def follows(self, i, j) -> bool:
        start, end, _ = self.calendar()
        return start[j] >= end[i]

    def weeks(self, i) -> range:
        start, end, _ = self.calendar()
        return range(int(start[i]), int(end[i]))

    def played_weeks(self, i) -> range:
        """Weeks that count for fatigue."""
        _, end, first = self.calendar()
        return range(int(first[i]), int(end[i]))

    def via_home(self, free_weeks: int) -> bool:
        """Does the player go home between two events with this many free weeks between them?"""
        return self.home_gap is not None and free_weeks >= self.home_gap

    def stops(self, plan) -> list:
        """Places in the order they are visited, starting and ending at home.

        Because of the returns home, adding an event can make a route cheaper.
        """
        _, end, first = self.calendar()
        lat, lon = self.events.lat.to_numpy(), self.events.lon.to_numpy()
        stops, before = [self.home], None
        for i in self.route(plan):
            if before is not None and self.via_home(first[i] - end[before]):
                stops.append(self.home)
            stops.append((lat[i], lon[i]))
            before = i
        return stops + [self.home]

    # Hot paths below read columns as numpy arrays: pandas .iat per element made annealing 10x slower.
    def route(self, plan) -> list:
        start = self.events.start_week.to_numpy()
        return sorted(plan, key=lambda i: start[i])

    def cost(self, plan) -> float:
        if not plan:
            return 0.0
        stops = self.stops(plan)
        lodging = (LODGING_PER_WEEK * self.events.duration_weeks.to_numpy()[list(plan)].sum()
                   + self.events.extra_lodging.to_numpy()[list(plan)].sum())
        return sum(map(travel_cost, stops, stops[1:])) + float(lodging)

    def km(self, plan) -> float:
        """Flown distance, including the returns home."""
        stops = self.stops(plan)
        return sum(map(distance_km, stops, stops[1:]))

    def points(self, plan) -> float:
        """Expected points that count for the ranking.

        Any number of events may be played; those beyond the counting limit score nothing, but can still
        make a route cheaper by avoiding a return home.
        """
        plan, value, as_other = list(plan), self.events.points.to_numpy(), self.as_other
        if as_other[plan].sum() <= self.other_slots:
            return float(value[plan].sum())
        start, end, _ = self.calendar()
        return counted(plan, value, as_other, self.other_slots, (self.replaceable, self.replacer, start, end))

    @property
    def required(self) -> list:
        """ASSUMPTION for realism: a player plays every Grand Slam they can enter directly.

        The rulebook only says the result counts; skipping is allowed and scores zero.
        """
        flag = self.events.mandatory if self.require_masters else self.events.slam
        direct = self.events.eligible.to_numpy() & ~self.events.qualifying.to_numpy()
        required = {int(i) for i in np.flatnonzero(flag.to_numpy() & direct)} | set(self.must)
        return sorted(required - set(self.forbidden))

    def violations(self, plan) -> list:
        route, bad = self.route(plan), []
        e = self.events
        start, end, first = self.calendar()
        if not e.eligible.to_numpy()[list(plan)].all():
            bad.append("entry")
        if set(plan) & set(self.forbidden):
            bad.append("forbidden")
        if not set(self.required) <= set(plan):
            bad.append("required")
        if any(start[j] < end[i] for i, j in zip(route, route[1:])):  # not follows(i, j)
            bad.append("overlap")
        if self.cost(plan) > self.budget + 1e-6:
            bad.append("budget")
        played = {w for i in plan for w in range(first[i], end[i])}  # played_weeks(i)
        if any(all(w + k in played for k in range(self.max_weeks + 1)) for w in played):
            bad.append("fatigue")
        if self.max_events is not None and len(plan) > self.max_events:
            bad.append("events")
        if self.max_km is not None and plan and self.km(plan) > self.max_km + 1e-6:
            bad.append("distance")
        if any(self.jetlag(i, j) for i, j in zip(route, route[1:])):
            bad.append("jetlag")
        return bad


def load_problem(rank: int, budget: float, via_qualifying=None, **kwargs) -> Problem:
    """The 2025 instance for a player with this season-start ranking (31-100).

    via_qualifying: keys of the events entered through qualifying. Default: every event whose direct
    cut-off the ranking misses. Pass an empty set to allow direct entry only.
    """
    band = "31-60" if 31 <= rank <= 60 else "61-100" if 61 <= rank <= 100 else None
    assert band, "expected points exist only for ranks 31-100"
    t = pd.read_csv(ROOT / "data/processed/tournaments.csv")
    r = pd.read_csv(ROOT / "data/processed/expected_points.csv")
    r = r[r.band == band][["key", "expected_points", "qual_expected_points", "cutoff_rank"]]
    e = t.merge(r, on="key", validate="1:1").rename(columns={"expected_points": "points"})
    assert len(e) == len(t), "expected_points.csv is stale: run make all"  # the merge would drop events silently
    e["slam"] = e.category.eq("GS")
    direct = e.cutoff_rank.isna() | (rank <= e.cutoff_rank)
    e["qualifying"] = ~direct if via_qualifying is None else e.key.isin(via_qualifying)
    e["eligible"] = direct | e.qualifying
    # capped at direct entry: the qualifying estimate pools both bands, which could otherwise make
    # missing the cut-off worth more than making it
    e.loc[e.qualifying, "points"] = np.minimum(e.qual_expected_points, e.points)[e.qualifying]
    week_before = e.qualifying & e.slam  # Grand Slam qualifying is played the week before
    e.loc[week_before, "start_week"] -= 1
    e.loc[week_before, ["n_weeks", "duration_weeks"]] += 1
    e["extra_lodging"] = np.where(e.qualifying & ~e.slam, LODGING_PER_WEEK * QUALIFYING_NIGHTS / 7, 0.0)
    return Problem(e, budget, **kwargs)
