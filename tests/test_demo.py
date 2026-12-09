import pandas as pd
import pytest

from src import demo
from src.data.players import players_in_band
from src.evaluation.season_2025 import actual_season, homes, played_2025, swap
from src.optimization.problem import HOME, Problem, counted, distance_km, load_problem
from src.optimization.solvers import milp
from src.visualization.interactive import route_html
from tests.test_solvers import at_home, events


def test_distance_and_route_km_by_hand():
    london = (51.51, -0.13)
    assert distance_km(HOME, london) == pytest.approx(1264, rel=0.01) and distance_km(HOME, HOME) == 0
    away = ["away", 10, 2, 1, 1, *london, False, False, True]
    p = Problem(events([at_home("home", 10, 1), away]), budget=1e9)
    assert p.km([0, 1]) == pytest.approx(2 * distance_km(HOME, london)) and p.km([]) == 0


def test_itinerary_adds_up_to_the_route_cost():
    p = load_problem(80, 60_000)
    plan = milp(p)
    t = demo.itinerary(p, plan)
    assert len(t) == len(plan) + 1
    assert (t.travel_usd + t.lodging_usd).sum() == pytest.approx(p.cost(plan))
    assert t.points.sum() >= p.points(plan) - 0.5  # more when some result does not count
    assert list(t.week[:-1]) == sorted(t.week[:-1])


def test_demo_prints_a_route_and_draws_the_map(monkeypatch, capsys):
    out = demo.ROOT / "reports/demo/test_route.png"  # the printed path is relative to the project
    monkeypatch.setattr(demo, "OUT", out)
    try:
        assert demo.main(["--rank", "45", "--budget", "60000"]) == 0
        assert "Wimbledon" in capsys.readouterr().out and out.stat().st_size > 10_000
        assert "Wimbledon" in out.with_suffix(".html").read_text()
        name = players_in_band(45, 45).iloc[0]
        assert demo.main(["--player", f"{name.name_first} {name.name_last}"]) == 0
        printed = capsys.readouterr().out
        assert "real 2025 season" in printed and "model plan" in printed
    finally:
        out.unlink(missing_ok=True)
        out.with_suffix(".html").unlink(missing_ok=True)


def test_player_comparison_counts_the_real_season_like_the_evaluation(monkeypatch, capsys):
    out = demo.ROOT / "reports/demo/test_compare.png"
    monkeypatch.setattr(demo, "OUT", out)
    main_draws, outcomes = played_2025()
    cities, home_of = homes()
    for player in players_in_band(31, 100).itertuples():
        season = actual_season(player, home_of(player.player_id)[1], main_draws, outcomes, cities)
        actual, real, _, other, slots, *_ = season
        total = counted(real, actual.events.points.to_numpy(), other, slots, swap(actual, other))
        if abs(total - actual.points(real)) > 1:  # the planning rule would print something else
            break
    else:
        pytest.fail("no player whose season counts differently: the test checks nothing")
    row = pd.read_csv(demo.ROOT / "reports/evaluation_players.csv").set_index("player_id").loc[player.player_id]
    try:
        assert demo.main(["--player", f"{player.name_first} {player.name_last}"]) == 0
        printed = capsys.readouterr().out
        assert f"{len(real)} tournaments, {total:.0f} expected points" in printed
        assert f"{int(row.model_events)} tournaments, {row.model_expected:.0f} expected points" in printed
        assert f"real season {row.real_score:.0f}, model plan {row.model_score:.0f}" in printed
        assert "main draw" in printed
    finally:
        out.unlink(missing_ok=True)
        out.with_suffix(".html").unlink(missing_ok=True)


def test_player_comparison_passes_surface_and_masters_to_the_model(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(demo, "milp", lambda p: seen.append(p))  # no plan: only what was asked matters
    monkeypatch.setattr(demo, "cheapest", lambda p: None)
    name = players_in_band(45, 45).name_last.iat[0]
    demo.main(["--player", name])
    demo.main(["--player", name, "--surface", "Clay", "--surface-factor", "2", "--masters"])
    plain, changed = seen
    clay = (plain.events.surface == "Clay").to_numpy()
    assert changed.require_masters and not plain.require_masters
    assert (changed.events.points[clay] == 2 * plain.events.points[clay]).all()
    assert (changed.events.points[~clay] == plain.events.points[~clay]).all()


def test_player_comparison_explains_impossible_limits_and_rejects_ignored_options(capsys):
    name = players_in_band(45, 45).name_last.iat[0]
    assert demo.main(["--player", name, "--max-events", "1"]) == 1
    assert "no season satisfies the limits" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        demo.main(["--player", name, "--home", "Miami"])


@pytest.mark.parametrize("bad", [["--surface", "Clay", "--surface-factor", "-1"], ["--max-zones", "-1"],
                                 ["--max-weeks", "0"], ["--budget", "-5"]])
def test_demo_rejects_values_that_make_no_sense(bad):
    with pytest.raises(SystemExit):
        demo.main(["--rank", "45", "--budget", "60000"] + bad)
    with pytest.raises(SystemExit):
        demo.main(["--player", ""])


def test_html_map_escapes_text_and_labels_entries(tmp_path):
    p = Problem(events([at_home("<b>x</b>", 10, 1)]).assign(city="c", category="250"), budget=1e9)
    route_html(tmp_path / "m.html", ("<script>t</script>", p, [0], "main draw"))
    page = (tmp_path / "m.html").read_text()
    assert "<script>t" not in page and "<b>x" not in page and "main draw" in page
    assert ">1<title>" in page  # a lone route carries its order of play on the map


def test_demo_explains_a_budget_that_is_too_small_and_rejects_a_bad_rank(capsys):
    assert demo.main(["--rank", "45", "--budget", "1000"]) == 1
    assert "No route" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        demo.main(["--rank", "10", "--budget", "60000"])
