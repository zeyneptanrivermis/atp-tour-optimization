"""Why two things are assumptions and not estimates: surface skill and injury risk, from 2022-2024.

1. Surface: does a player's edge on a surface in 2022-2023 show again in 2024?
2. Fatigue: does the share of matches ending in a retirement rise with the weeks played in a row?

Tour-level main draws only: weeks spent at Challengers are not seen.

Run: python3 -m src.evaluation.diagnostics
"""
import pandas as pd

from src.features.expected_points import HISTORY, load, main_draw_points, results, with_group
from src.optimization.problem import ROOT

MIN_EVENTS = 5  # per player, surface and period
STREAK_CAP = 5


def persistence(d: pd.DataFrame) -> pd.DataFrame:
    """Correlation of the surface edge before the last year with that in the last year, all and per surface.

    d: one row per result with year, player, surface and points relative to the group average.
    Edge: a player's mean on a surface minus their mean over all surfaces.
    """

    def edge(x):
        on = x.groupby(["player", "surface"]).relative.agg(["mean", "size"])
        on = on[on["size"] >= MIN_EVENTS]
        overall = x.groupby("player").relative.mean()
        return on["mean"] - overall.reindex(on.index.get_level_values(0)).to_numpy()

    last = d.year.max()
    both = pd.concat([edge(d[d.year < last]), edge(d[d.year == last])], axis=1, keys=["before", "last"]).dropna()
    parts = [("all", both)] + list(both.groupby(level="surface"))
    return pd.DataFrame([{"surface": name, "player_surface_pairs": len(g),
                          "correlation": round(g.before.corr(g["last"]), 3) if len(g) > 2 else None}
                         for name, g in parts])


def surface_persistence(matches: pd.DataFrame) -> pd.DataFrame:
    res = with_group(results(matches))
    res = res.merge(matches[["year", "tourney_id", "surface"]].drop_duplicates(), on=["year", "tourney_id"])
    points = pd.read_csv(ROOT / "data/manual/points_2025.csv", index_col="table")
    res["earned"] = pd.concat([main_draw_points(d, points.loc[g]) for g, d in res.groupby("group")])
    d = res[res["rank"].between(31, 100)]
    return persistence(d.assign(relative=d.earned / d.groupby("group").earned.transform("mean")))


def weeks_played(matches: pd.DataFrame) -> set:
    """(player, week) pairs. At a Grand Slam or 96-player Masters, reaching the last 16 means a second week."""
    week = pd.to_datetime(matches.tourney_date.astype(str), format="%Y%m%d").dt.to_period("W")
    long = matches.tourney_level.eq("G") | (matches.tourney_level.eq("M") & (matches.draw_size > 64))
    second = long & matches["round"].isin(["R16", "QF", "SF", "F"])
    played = set()
    for side in ("winner_id", "loser_id"):
        played |= set(zip(matches[side], week)) | set(zip(matches[side][second], week[second] + 1))
    return played


def retirements_by_streak(matches: pd.DataFrame) -> pd.DataFrame:
    """For players ranked 31-100: share of matches lost by retiring, by weeks played in a row before.

    Walkovers are left out: no match was played.
    """
    m = matches[~matches.score.str.contains("W/O", na=False)]
    week = pd.to_datetime(m.tourney_date.astype(str), format="%Y%m%d").dt.to_period("W")
    played = weeks_played(m)

    def streak(player, week):
        n = 0
        while n < STREAK_CAP and (player, week - n - 1) in played:
            n += 1
        return n

    sides = []
    for side in ("winner", "loser"):
        mine = m[f"{side}_rank"].between(31, 100)
        gave_up = m.score[mine].str.contains("RET|DEF", na=False) & (side == "loser")
        sides.append(pd.DataFrame({"weeks_in_a_row": [streak(p, w) for p, w in zip(m[f"{side}_id"][mine], week[mine])],
                                   "retired": gave_up.to_numpy()}))
    out = pd.concat(sides).groupby("weeks_in_a_row").retired.agg(matches="size", retirements="sum")
    return out.assign(pct=(100 * out.retirements / out.matches).round(2)).reset_index()


if __name__ == "__main__":
    matches = pd.concat([load(y) for y in HISTORY])
    surfaces = surface_persistence(matches)
    surfaces.to_csv(ROOT / "reports/diag_surface.csv", index=False)
    retirements = retirements_by_streak(matches)
    retirements.to_csv(ROOT / "reports/diag_retirements.csv", index=False)
    print(surfaces.to_string(index=False))
    print(retirements.to_string(index=False))
    print("-> reports/diag_surface.csv, reports/diag_retirements.csv")
