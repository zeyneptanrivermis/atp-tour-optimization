"""Live demo: the best 2025 route for one player.

Run: python3 -m src.demo --rank 45 --budget 60000 [--home Madrid] [--masters] [scenario limits]
     python3 -m src.demo --player "First Last"    (their real 2025 season next to the model's, same budget)
"""
import argparse
from dataclasses import replace

import pandas as pd

from src.data.tournaments import WEEK_1
from src.data.players import players_in_band
from src.evaluation.season_2025 import actual_season, homes, played_2025, real_score
from src.optimization.problem import ROOT, Problem, favour_surface, load_problem, travel_cost
from src.optimization.solvers import cheapest, milp
from src.visualization.figures import route_figure
from src.visualization.interactive import route_html

OUT = ROOT / "reports/demo/route.png"


def itinerary(p: Problem, plan: list, main_label: str = "direct") -> pd.DataFrame:
    """One row per event in date order, then the flight home. The two cost columns add up to p.cost(plan)."""
    _, end, first = p.calendar()  # first: first week actually played
    rows, here, before = [], p.home, None
    for i in p.route(plan):
        returned = before is not None and p.via_home(first[i] - end[before])
        travel = (travel_cost(here, p.home) + travel_cost(p.home, p.place(i))) if returned else travel_cost(here, p.place(i))
        e = p.events.iloc[i]
        rows.append({"week": int(first[i]), "date": (WEEK_1 + pd.Timedelta(weeks=int(first[i]) - 1)).strftime("%d %b"),
                     "tournament": e.key, "city": e.city, "category": e.category,
                     "entry": "qualifying" if e.qualifying else main_label, "points": round(float(e.points), 1),
                     "travel_usd": travel, "lodging_usd": float(p.lodging(i)), "via_home": "yes" if returned else ""})
        here, before = p.place(i), i
    rows.append({"week": "", "date": "", "tournament": "(return home)", "city": "", "category": "", "entry": "",
                 "points": 0.0, "travel_usd": travel_cost(here, p.home), "lodging_usd": 0.0, "via_home": ""})
    return pd.DataFrame(rows)


def show(title: str, p: Problem, plan: list, total: float = None, main_label: str = "direct") -> None:
    """total: the counted points, when the season was not counted by the planning rule."""
    total = p.points(plan) if total is None else total
    table = itinerary(p, plan, main_label)
    print(f"\n{title}")
    print(table.to_string(index=False, formatters={c: "{:,.0f}".format for c in ("travel_usd", "lodging_usd")}))
    print(f"{len(plan)} tournaments, {total:.0f} expected points, {p.cost(plan):,.0f} USD, "
          f"{p.km(plan):,.0f} km")
    dropped = float(table.points.sum()) - total
    if dropped > 0.5:
        print(f"{dropped:.0f} of the listed points do not count (rule 9.03.B: counting limit and replacements)")


def save_maps(*routes) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    figure = route_figure(*(r[:3] for r in routes))
    figure.tight_layout()
    figure.savefig(OUT, dpi=200)
    route_html(OUT.with_suffix(".html"), *routes)  # a fourth item names a main-draw entry
    print(f"\nMaps: {OUT.relative_to(ROOT)}, {OUT.with_suffix('.html').relative_to(ROOT)}")


def no_route(p: Problem) -> str:
    free = cheapest(p)  # None: the limits alone rule every season out
    return ("No route: no season satisfies the limits." if free is None
            else f"No route: the cheapest possible season costs {p.cost(free):,.0f} USD.")


def stored_scores(player_id: int) -> pd.Series:
    """The player's row of the 2025 evaluation (scores of the real season and of the plain model plan)."""
    return pd.read_csv(ROOT / "reports/evaluation_players.csv").set_index("player_id").loc[player_id]


def yardstick(player_id: int, changed: bool) -> None:
    """The comparison of the paper: both seasons scored with the 2025 group averages."""
    print("\nThe expected points above (2022-2024) are what the model maximises, so they favour it: "
          "they are not the comparison.")
    if changed:
        print("No 2025 score: it is stored only for the model plan without scenario options.")
        return
    row = stored_scores(player_id)
    print(f"Scored with 2025 group averages: real season {row.real_score:.0f}, model plan {row.model_score:.0f}")


def comparison(player, limits: dict, masters: bool = False, surface: str = None, factor: float = 1.3) -> tuple:
    """(who, real season, model problem, model plan or None), same money and home on both sides."""
    main_draws, outcomes = played_2025()
    cities, home_of = homes()
    country, home = home_of(player.player_id)
    season = actual_season(player, home, main_draws, outcomes, cities)
    p = replace(load_problem(player.rank, season.budget, home=home, require_masters=masters), **limits)
    if surface:  # both sides are listed with the same expectations
        p.events = favour_surface(p.events, surface, factor)
        season.problem.events = favour_surface(season.problem.events, surface, factor)
    who = f"{player.name_first} {player.name_last} ({country}, rank {player.rank})"
    return who, season, p, milp(p)


def compare(name: str, limits: dict, masters: bool = False, surface: str = None, factor: float = 1.3) -> int:
    """One evaluation player: real 2025 season against the model plan with the same money and home."""
    players = players_in_band(31, 100)
    full = (players.name_first + " " + players.name_last)
    found = players[full.str.lower().str.contains(name.lower(), regex=False)]
    if len(found) != 1:
        print(f"{len(found)} players match {name!r}. Players: {', '.join(full if found.empty else full[found.index])}")
        return 1
    player = next(found.itertuples())
    who, season, p, plan = comparison(player, limits, masters, surface, factor)
    actual, real, budget = season.problem, season.events, season.budget
    # how a real main draw was entered (direct, wild card, a later ranking) is not told apart
    show(f"{who}: real 2025 season", actual, real, real_score(season, actual.events.points.to_numpy()),
         main_label="main draw")
    if plan is None:
        print("\n" + no_route(p))
        return 1
    assert not p.violations(plan), p.violations(plan)
    show(f"{who}: model plan, budget {budget:,.0f} USD", p, plan)
    yardstick(player.player_id, changed=bool(limits) or masters or bool(surface))
    save_maps(("Real 2025 season", actual, real, "main draw"), ("Model plan", p, plan))
    return 0


def main(argv=None):
    cities = pd.read_csv(ROOT / "data/manual/cities.csv").set_index("city")
    parser = argparse.ArgumentParser(description="Best 2025 ATP route for a player ranked 31-100.")
    parser.add_argument("--player", help="compare with this player's real 2025 season instead of --rank/--budget")
    parser.add_argument("--rank", type=int, help="season-start ranking, 31-100")
    parser.add_argument("--budget", type=float, help="travel and lodging budget in USD")
    parser.add_argument("--home", choices=sorted(cities.index), metavar="CITY")
    parser.add_argument("--masters", action="store_true", help="also require the mandatory Masters 1000")
    parser.add_argument("--max-weeks", type=int, help="most consecutive weeks played")
    parser.add_argument("--max-events", type=int, help="most tournaments in the season")
    parser.add_argument("--max-km", type=float, help="most kilometres flown")
    parser.add_argument("--max-zones", type=float, help="most time zones between back-to-back events")
    parser.add_argument("--surface", choices=("Clay", "Grass", "Hard"), help="surface the player is better on")
    parser.add_argument("--surface-factor", type=float, default=1.3, help="points multiplier on --surface")
    args = parser.parse_args(argv)
    limits = {name: getattr(args, name) for name in ("max_weeks", "max_events", "max_km", "max_zones")
              if getattr(args, name) is not None}
    for name, low in (("budget", 0), ("max_weeks", 1), ("max_events", 0), ("max_km", 0), ("max_zones", 0)):
        if getattr(args, name) is not None and getattr(args, name) < low:
            parser.error(f"--{name.replace('_', '-')} must be at least {low}")
    if args.surface_factor <= 0:
        parser.error("--surface-factor must be positive")
    if args.player is not None:
        if not args.player.strip():
            parser.error("--player needs a name")
        given = [f"--{name}" for name in ("rank", "budget", "home") if getattr(args, name) is not None]
        if given:
            parser.error(f"--player brings its own rank, budget and home: drop {', '.join(given)}")
        return compare(args.player, limits, args.masters, args.surface, args.surface_factor)
    if args.rank is None or args.budget is None:
        parser.error("give --rank and --budget, or --player")
    if not 31 <= args.rank <= 100:
        parser.error("--rank must be between 31 and 100")

    args.home = args.home or "Madrid"
    p = load_problem(args.rank, args.budget, home=tuple(cities.loc[args.home, ["lat", "lon"]]),
                     require_masters=args.masters, **limits)
    if args.surface:
        p.events = favour_surface(p.events, args.surface, args.surface_factor)
    plan = milp(p)
    if plan is None:
        print("\n" + no_route(p))
        return 1
    assert not p.violations(plan), p.violations(plan)
    title = f"Rank {args.rank}, home {args.home}, budget {args.budget:,.0f} USD"
    show(title, p, plan)
    save_maps((title, p, plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
