import pandas as pd

from src.evaluation.diagnostics import persistence, retirements_by_streak


def test_retirements_by_weeks_in_a_row_by_hand():
    # player 1 reaches the last 16 of a Slam (two weeks), then plays two more weeks and retires in the last
    # player 5 goes out in the first round of the same Slam: one week only
    rows = [("G", 20240115, 128, "R16", 1, 2, "6-0 6-0"), ("G", 20240115, 128, "R128", 3, 5, "6-0 6-0"),
            ("A", 20240129, 32, "R32", 1, 3, "6-0 6-0"), ("A", 20240129, 32, "R32", 5, 3, "6-0 6-0"),
            ("A", 20240205, 32, "R32", 4, 1, "2-0 RET"), ("A", 20240212, 32, "R32", 4, 6, "W/O")]
    m = pd.DataFrame(rows, columns=["tourney_level", "tourney_date", "draw_size", "round", "winner_id", "loser_id",
                                    "score"])
    ranked = {1: 50, 5: 60}
    m = m.assign(winner_rank=m.winner_id.map(ranked).fillna(200), loser_rank=m.loser_id.map(ranked).fillna(200))
    t = retirements_by_streak(m).set_index("weeks_in_a_row")
    # player 1: 0 weeks before the Slam, 2 before the next event, 3 before the last; player 5: 0 and, after
    # a free week, 0. The walkover is not a match.
    assert t.matches.to_dict() == {0: 3, 2: 1, 3: 1}
    assert t.retirements.to_dict() == {0: 0, 2: 0, 3: 1}


def test_surface_edge_persistence():
    rows = []
    for player, edge in enumerate((1.0, 0.5, -0.5, -1.0)):  # the same edge in both years
        for year in (2023, 2024):
            rows += [(year, player, "Clay", 1 + edge)] * 5 + [(year, player, "Hard", 1 - edge)] * 5
    d = pd.DataFrame(rows, columns=["year", "player", "surface", "relative"])
    out = persistence(d).set_index("surface")
    assert out.player_surface_pairs["all"] == 8 and out.correlation["all"] == 1
    d.loc[d.year == 2024, "relative"] = 2 - d.relative[d.year == 2024]  # reversed in the last year
    assert persistence(d).set_index("surface").correlation["all"] == -1
