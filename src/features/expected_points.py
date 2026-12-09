"""Expected ranking points per tournament and ranking band, using only seasons before the target one.

r_i = sum over rounds of P(round reached | band, group) * points(round, group)
group = points table of the event (GS, M96, M56, 500, 250, 500-48, 250-48);
32-draw 500s and 250s are further split into strong / weak fields.

Two entry routes, estimated separately:
  direct     - main draw players who did not come through qualifying (not Q / LL)
  qualifying - everyone who played qualifying: qualifying points, plus the main draw if they got in

Run: python3 -m src.features.expected_points
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEASON = 2025
HISTORY = (2022, 2023, 2024)
BANDS = {"31-60": (31, 60), "61-100": (61, 100)}  # both outside the top-30 commitment rules
MIN_SAMPLES = 30
ROUNDS = ["R128", "R64", "R32", "R16", "QF", "SF", "F"]
NOT_KNOCKOUT = ("United Cup", "Laver Cup", "Atp Cup", "NextGen Finals", "Tour Finals")
# Sackmann marks 250s and 500s alike ("A"); these were the ATP 500s of 2022-2024 (13 per season)
ATP_500 = {"rotterdam", "rio de janeiro", "acapulco", "dubai", "barcelona", "halle", "queen's club",
           "hamburg", "washington", "beijing", "tokyo", "basel", "vienna"}
ATP_500_ONE_SEASON = {("astana", 2022)}
# a high quantile, not the maximum: single protected or mislabelled entries sit far below the real cut-off
CUTOFF_QUANTILE = 0.95


def load(year: int) -> pd.DataFrame:
    """Tour-level matches from Jeff Sackmann / Tennis Abstract, CC BY-NC-SA 4.0 [sackmann]."""
    m = pd.read_csv(ROOT / f"data/raw/sackmann/atp/atp_matches_{year}.csv")
    m = m[m.tourney_level.isin(["G", "M", "A"]) & ~m.tourney_name.isin(NOT_KNOCKOUT)]
    return m.assign(event=m.tourney_name.str.lower().str.strip(), year=year)


def load_qualifying(year: int) -> pd.DataFrame:
    """Tour-level qualifying matches (the file also holds Challengers)."""
    m = pd.read_csv(ROOT / f"data/raw/sackmann/atp/atp_matches_qual_chall_{year}.csv")
    m = m[m.tourney_level.isin(["G", "M", "A"]) & m["round"].isin(["Q1", "Q2", "Q3"])]
    return m.assign(event=m.tourney_name.str.lower().str.strip(), year=year)


def results(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per (event, year, player): rank, entry type and round reached."""
    first_round = (matches[matches["round"].isin(ROUNDS)]
                   .assign(i=lambda m: m["round"].map(ROUNDS.index))
                   .groupby(["year", "tourney_id"]).i.min())
    sides = [matches.rename(columns={f"{s}_id": "player", f"{s}_rank": "rank", f"{s}_entry": "entry"})
             .assign(won=s == "winner") for s in ("winner", "loser")]
    cols = ["year", "tourney_id", "event", "tourney_level", "draw_size", "round", "player", "rank", "entry", "won"]
    p = pd.concat([s[cols] for s in sides])
    p = p[p["round"].isin(ROUNDS)].assign(i=lambda p: p["round"].map(ROUNDS.index))

    keys = ["year", "tourney_id", "player"]
    last = p.sort_values("i").groupby(keys, as_index=False).tail(1).copy()
    n_wins = p.groupby(keys).won.sum()
    last["wins"] = n_wins.loc[pd.MultiIndex.from_frame(last[keys])].to_numpy()
    last["result"] = last["round"].where(~(last.won & last["round"].eq("F")), "W")
    # rulebook 9.03.G.2: losing the first match after a bye earns first-round points
    bye_loss = ~last.won & last.wins.eq(0)
    start = first_round.loc[pd.MultiIndex.from_frame(last[["year", "tourney_id"]])].to_numpy()
    last.loc[bye_loss, "result"] = [ROUNDS[i] for i in start[bye_loss.to_numpy()]]
    # rounds advanced past the first one (a bye counts if the player then won; losing right after a bye
    # does not), and the 9.03.G.2 rule: wild cards at Slams and Masters get nothing for a first-match loss
    position = last.result.map({r: i for i, r in enumerate(ROUNDS + ["W"])}).to_numpy()
    last["rounds_advanced"] = position - start
    last["no_points"] = last.entry.eq("WC") & last.tourney_level.isin(["G", "M"]) & (last.rounds_advanced == 0)
    return last.drop(columns=["round", "won", "wins", "i"]).reset_index(drop=True)  # sides share labels


def group_of(category: str, draw: int) -> str:
    """Name of the points table. category: GS, M1000, 500 or 250."""
    if category == "GS":
        return "GS"
    if category == "M1000":
        return "M96" if draw > 64 else "M56"  # Sackmann rounds past draws up to 64 / 128
    return category + ("-48" if draw > 32 else "")


def past_category(level: str, event: str, year: int) -> str:
    if level in ("G", "M"):
        return {"G": "GS", "M": "M1000"}[level]
    return "500" if event in ATP_500 or (event, year) in ATP_500_ONE_SEASON else "250"


def main_draw_points(sample: pd.DataFrame, table: pd.Series) -> pd.Series:
    """Points each main-draw row earns under one points table."""
    earned = table.reindex(sample.result).set_axis(sample.index)
    return earned.mask(sample.no_points, 0)


def with_group(res: pd.DataFrame) -> pd.DataFrame:
    return res.assign(group=[group_of(past_category(l, e, y), d)
                             for l, e, y, d in zip(res.tourney_level, res.event, res.year, res.draw_size)])


def qualifying_outcomes(qual: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    """One row per (event, year, player) in qualifying: how it ended and what happened in the main draw.

    res: results() of the same seasons' main draws, with a group column.
    """
    keys = ["year", "tourney_id", "player"]
    order = {"Q1": 1, "Q2": 2, "Q3": 3}
    sides = [qual.rename(columns={f"{s}_id": "player", f"{s}_rank": "rank"}).assign(won=s == "winner")
             for s in ("winner", "loser")]
    q = pd.concat([s[keys + ["rank", "round", "won"]] for s in sides])
    q = q.assign(step=q["round"].map(order))
    last = q.sort_values("step").groupby(keys, as_index=False).tail(1)
    final_step = q.groupby(["year", "tourney_id"]).step.max()
    final = final_step.loc[pd.MultiIndex.from_frame(last[["year", "tourney_id"]])].to_numpy()
    out = last[keys + ["rank"]].assign(
        qualified=last.won.to_numpy() & (last.step.to_numpy() == final),
        last_round_loss=~last.won.to_numpy() & (last.step.to_numpy() == final),
        second_round_loss=~last.won.to_numpy() & (last.step.to_numpy() == 2) & (final == 3))
    events = res.drop_duplicates(["year", "tourney_id"])[["year", "tourney_id", "event", "group"]]
    out = out.merge(events, on=["year", "tourney_id"])
    # rounds_advanced is missing for players who did not get in (qualifiers and lucky losers have it)
    return out.merge(res[keys + ["rounds_advanced"]], on=keys, how="left")


def qualifying_points(outcomes: pd.DataFrame, group: str) -> pd.Series:
    """Points each qualifying row would earn at an event of this group."""
    extra = pd.read_csv(ROOT / "data/manual/qualifying_points_2025.csv", index_col="table").loc[group]
    table = pd.read_csv(ROOT / "data/manual/points_2025.csv", index_col="table").loc[group]
    first = {"GS": "R128", "M96": "R128", "M56": "R64", "500": "R32", "250": "R32"}.get(group, "R64")
    ladder = table[list(table.index[:list(table.index).index(first) + 1])].to_numpy()[::-1]  # by rounds advanced
    got_in = outcomes.rounds_advanced.notna()
    advanced = outcomes.rounds_advanced.fillna(0).astype(int).clip(0, len(ladder) - 1)
    earned = sum(extra[c] * outcomes[c] for c in ("qualified", "last_round_loss", "second_round_loss"))
    return earned + pd.Series(ladder[advanced], index=outcomes.index).where(got_in, 0)


def qualifying_family(group: str) -> list:
    """Groups pooled with this one when its own qualifying sample is too small."""
    return ["M96", "M56"] if group.startswith("M") else ["500", "250", "500-48", "250-48"]


def qualifying_expected(tournaments: pd.DataFrame, history: pd.DataFrame, qual: pd.DataFrame,
                        samples: dict = None) -> pd.DataFrame:
    """Expected points of the qualifying route per event, from all players ranked 31-100.

    The two bands are pooled: players ranked 31-60 rarely play qualifying.
    samples, if given, receives the points behind each mean, by key.
    """
    assert history.year.max() < SEASON and qual.year.max() < SEASON, "planning data must predate the target season"
    o = qualifying_outcomes(qual, with_group(results(history)))
    o = o[o["rank"].between(31, 100)]
    rows = []
    for r in tournaments.itertuples():
        group = group_of(r.category, r.draw_size)
        sample = o[o.group == group]
        if len(sample) < MIN_SAMPLES:  # pool the category family: rounds advanced, not round names, carry over
            sample = o[o.group.isin(qualifying_family(group))]
        assert len(sample) >= MIN_SAMPLES, (r.key, len(sample))
        earned = qualifying_points(sample, group)
        if samples is not None:
            samples[r.key] = earned.to_numpy(dtype=float)
        rows.append({"key": r.key, "qual_n_samples": len(sample), "qual_expected_points": round(earned.mean(), 2)})
    return pd.DataFrame(rows)


def build(tournaments: pd.DataFrame, history: pd.DataFrame, split_fields: bool = True,
          samples: dict = None) -> pd.DataFrame:
    """samples, if given, receives the points behind each mean, by (key, band)."""
    assert history.year.max() < SEASON, "planning data must predate the target season"
    points = pd.read_csv(ROOT / "data/manual/points_2025.csv", index_col="table")
    res = with_group(results(history))

    last = res[res.year == res.year.max()]
    events = last.groupby("event").agg(group=("group", "first"), field=("rank", "median"))
    # NaN cut-off (no event last season) means "treat the player as eligible"
    events["cutoff"] = last[last.entry.isna()].groupby("event")["rank"].quantile(CUTOFF_QUANTILE)
    group_cutoff = events.groupby("group").cutoff.median()

    t = tournaments.copy()
    t["group"] = [group_of(c, d) for c, d in zip(t.category, t.draw_size)]
    before = events.reindex(t.key.str.lower())
    # a new category or draw size makes last season's field and cut-off irrelevant
    same = before.group.to_numpy() == t.group.to_numpy()
    changed = before.group.notna().to_numpy() & ~same
    t["field_median_rank"] = before.field.where(same).to_numpy()
    t["cutoff_rank"] = before.cutoff.where(same).to_numpy()
    t.loc[changed, "cutoff_rank"] = t.group[changed].map(group_cutoff)
    t["cutoff_rank"] = t.cutoff_rank.round()

    # strong = field median rank at or below the middle 2025 event of the same category
    field = res.groupby(["year", "tourney_id"])["rank"].transform("median")
    split = t[t.group.isin(["500", "250"])].groupby("group").field_median_rank.median()
    res["strength"] = (field <= res.group.map(split)).map({True: "strong", False: "weak"})
    t["strength"] = None
    known = t.group.isin(split.dropna().index) & t.field_median_rank.notna()
    t.loc[known, "strength"] = (t.field_median_rank[known] <= t.group[known].map(split)).map(
        {True: "strong", False: "weak"})

    rows = []
    direct = res[~res.entry.isin(["Q", "LL"])]
    for band, (lo, hi) in BANDS.items():
        b = direct[direct["rank"].between(lo, hi)]
        for r in t.itertuples():
            sample, label = b[b.group == r.group], r.group
            if split_fields and r.strength is not None:
                part = sample[sample.strength == r.strength]
                if len(part) >= MIN_SAMPLES:
                    sample, label = part, f"{r.group}-{r.strength}"
            if len(sample) < MIN_SAMPLES and r.category in ("250", "500"):
                # pool 250s and 500s of the same draw size: same round labels
                other = [group_of(c, r.draw_size) for c in ("250", "500")]
                sample, label = b[b.group.isin(other)], "+".join(other)
            earned = main_draw_points(sample, points.loc[r.group])
            if samples is not None:
                samples[r.key, band] = earned.to_numpy(dtype=float)
            rows.append({"key": r.key, "band": band, "group": label, "n_samples": len(sample),
                         "field_median_rank": r.field_median_rank, "cutoff_rank": r.cutoff_rank,
                         "expected_points": round(earned.mean(), 2)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tournaments = pd.read_csv(ROOT / "data/processed/tournaments.csv")
    history = pd.concat([load(y) for y in HISTORY])
    qualifying = qualifying_expected(tournaments, history, pd.concat([load_qualifying(y) for y in HISTORY]))
    out = build(tournaments, history).merge(qualifying, on="key", validate="m:1")
    out.to_csv(ROOT / "data/processed/expected_points.csv", index=False)
    print(f"{len(out)} rows -> data/processed/expected_points.csv")
