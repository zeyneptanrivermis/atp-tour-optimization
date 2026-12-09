"""Paper figures from the committed result tables (PDF for the paper, PNG to look at).

Run: python3 -m src.visualization.figures
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluation.scaling import with_gap  # noqa: E402
from src.optimization.problem import ROOT, load_problem  # noqa: E402

OUT = ROOT / "reports/figures"
# two validated categorical colours; every series also differs by line style or marker (grayscale print)
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c"
COLUMN, PAGE = 3.5, 7.16  # IEEE widths in inches
RANK_STYLE = {45: (BLUE, "o"), 80: (ORANGE, "s")}
METHODS = {"milp": ("MILP (exact)", BLUE, "o", "-"), "greedy": ("Greedy", ORANGE, "s", "--"),
           "anneal": ("SA, 20k iterations", AQUA, "^", ":"), "anneal_long": ("SA, 400n iterations", YELLOW, "D", "-.")}
LABELS = {"TRAVEL_FIXED": "Fixed travel cost", "TRAVEL_PER_KM": "Cost per km", "LODGING_PER_WEEK": "Lodging per week",
          "QUALIFYING_NIGHTS": "Qualifying nights", "max_weeks": "Max consecutive weeks", "home": "Home city",
          "home_gap": "Free weeks before going home", "max_events": "Max tournaments",
          "max_zones": "Max time zones back to back", "surface": "30% better on"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 4, "legend.frameon": False,
                     "pdf.fonttype": 42})


def save(figure, name: str):
    figure.tight_layout()
    figure.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    figure.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(figure)
    print(f"-> reports/figures/{name}.pdf")


def budget_curve():
    d = pd.read_csv(ROOT / "reports/exp_budget.csv")
    figure, ax = plt.subplots(figsize=(COLUMN, 3.1))
    for (rank, required), g in d.groupby(["rank", "required"]):
        colour, marker = RANK_STYLE[rank]
        extra = required == "slams+masters"
        ax.plot(g.budget / 1000, g.points, color=colour, linestyle="--" if extra else "-",
                marker=marker, markerfacecolor="white" if extra else colour, markevery=3,
                label=f"rank {rank}, {'+ mandatory Masters' if extra else 'Grand Slams required'}")
    ax.set_xlabel("Budget (thousand USD)")
    ax.set_ylabel("Expected ranking points")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=1)
    save(figure, "budget_curve")


def sensitivity():
    d = pd.read_csv(ROOT / "reports/exp_sensitivity.csv", dtype={"value": str}).fillna({"value": ""})
    rows = d[d["rank"].eq(45) & d.parameter.ne("base")]
    names = [f"{LABELS[p]} = {v.removesuffix('.0')}" for p, v in zip(rows.parameter, rows.value)]
    figure, axes = plt.subplots(1, 2, figsize=(PAGE, 4.4), sharey=True)
    for rank, offset in ((45, -0.17), (80, 0.17)):
        g, base = d[d["rank"].eq(rank) & d.parameter.ne("base")], d[d["rank"].eq(rank) & d.parameter.eq("base")]
        colour, marker = RANK_STYLE[rank]
        y = [i + offset for i in range(len(g))]
        # a surface factor raises points by construction, so only its route overlap is shown
        change = (100 * (g.points / base.points.iat[0] - 1)).mask(g.parameter.eq("surface"))
        axes[0].plot(change, y, marker, color=colour, label=f"rank {rank}")
        axes[1].plot(g.jaccard_with_base, y, marker, color=colour)
    extra, base = d[d["rank"].eq(95)], d[d["rank"].eq(95) & d.parameter.eq("base")]
    extra = extra[extra.parameter.ne("base")]
    y = [i for i, p in enumerate(rows.parameter) if p == "QUALIFYING_NIGHTS"]
    axes[0].plot(100 * (extra.points / base.points.iat[0] - 1), y, "D", color=AQUA, label="rank 95")
    axes[1].plot(extra.jaccard_with_base, y, "D", color=AQUA)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    axes[0].axvline(0, color=GRAY, linewidth=0.8)
    axes[0].set_xlabel("Change in expected points (%)")
    axes[1].set_xlabel("Route overlap with base plan (Jaccard)")
    axes[1].set_xlim(0, 1.05)
    axes[0].legend(loc="lower left")
    save(figure, "sensitivity")


def scaling():
    d = with_gap(pd.read_csv(ROOT / "reports/scaling.csv"))
    g = d.groupby(["method", "events"])[["seconds", "below_bound_pct"]].median()
    figure, axes = plt.subplots(1, 2, figsize=(PAGE, 2.5))
    for method, (label, colour, marker, line) in METHODS.items():
        m = g.loc[method]
        # MILP is drawn as a large ring under the others, so a series on top of it does not hide it
        ring = {"markersize": 9, "markerfacecolor": "white"} if method == "milp" else {}
        axes[0].plot(m.index, m.seconds, color=colour, marker=marker, linestyle=line, label=label, **ring)
        axes[1].plot(m.index, m.below_bound_pct, color=colour, marker=marker, linestyle=line, **ring)
    sizes = sorted(d.events.unique())
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(sizes, [str(s) for s in sizes])
        ax.minorticks_off()
        ax.set_xlabel("Tournaments in the instance")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Median time (s)")
    axes[1].set_ylabel("Median gap to MILP bound (%)")
    axes[0].legend(loc="lower right")
    save(figure, "scaling")


def tradeoff():
    d = pd.read_csv(ROOT / "reports/exp_tradeoff.csv").dropna(subset=["points"])
    figure, ax = plt.subplots(figsize=(COLUMN, 2.6))
    for rank, g in d.groupby("rank"):
        colour, marker = RANK_STYLE[rank]
        ax.plot(g.km / 1000, g.points, color=colour, marker=marker, label=f"rank {rank}")
    ax.set_xlabel("Distance flown (thousand km)")
    ax.set_ylabel("Expected ranking points")
    ax.legend(loc="lower right")
    save(figure, "tradeoff")


EUROPE = (-11, 30, 35, 60)  # lon, lon, lat, lat


def land_rings() -> list:
    """Land outlines from Natural Earth, public domain [naturalearth]."""
    land = json.loads((ROOT / "data/external/ne_110m_land.geojson").read_text())["features"]
    return [ring for feature in land for ring in feature["geometry"]["coordinates"]]


def route_figure(*routes):
    """World and Europe maps, one row per (title, problem, plan); the numbers give the order of play."""
    figure, grid = plt.subplots(len(routes), 2, figsize=(PAGE, 2.3 * len(routes)), width_ratios=(2.1, 1),
                                squeeze=False)
    rings = land_rings()
    for axes, (title, p, plan) in zip(grid, routes):
        route = p.route(plan)
        stops = p.stops(plan)  # includes the returns home
        visits = {}  # one label per city: "5, 14"
        for number, i in enumerate(route, 1):
            visits.setdefault(p.place(i), []).append(str(number))
        for ax, box in zip(axes, ((-130, 160, -45, 65), EUROPE)):
            for ring in rings:
                ax.fill(*zip(*ring), color="#e8e8e8", linewidth=0)
            lat, lon = zip(*stops)  # straight lines: schematic, not flight paths
            ax.plot(lon, lat, color=BLUE, linewidth=0.8, alpha=0.7)
            for (y, x), numbers in visits.items():
                ax.plot(x, y, "o", color=BLUE, markersize=4)
                inside = EUROPE[0] <= x <= EUROPE[1] and EUROPE[2] <= y <= EUROPE[3]
                visible = box[0] <= x <= box[1] and box[2] <= y <= box[3]
                if visible and (box == EUROPE or not inside):  # European numbers only on the zoomed map
                    ax.annotate(",".join(numbers), (x, y), xytext=(2, 2), textcoords="offset points", fontsize=6)
            ax.plot(p.home[1], p.home[0], "s", color=ORANGE, markersize=6, label="home")
            ax.set_xlim(box[:2])
            ax.set_ylim(box[2:])
            ax.set_aspect(1.25 if box == EUROPE else 1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
        x0, x1, y0, y1 = EUROPE
        axes[0].plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=GRAY, linewidth=0.7)
        axes[0].legend(loc="lower left")
        axes[0].set_title(title)
        axes[1].set_title("Europe")
    return figure


def route_example():
    """The base plan of experiment 7: rank 45, 60 000 USD."""
    d = pd.read_csv(ROOT / "reports/exp_ranks.csv")
    keys = d[d["rank"].eq(45) & d.budget.eq(60_000)].route.iat[0].split("; ")
    p = load_problem(45, 60_000)
    save(route_figure(("", p, [i for i, k in enumerate(p.events.key) if k in keys])), "route_map")


def evaluation():
    d = pd.read_csv(ROOT / "reports/evaluation_players.csv").dropna(subset=["model_score"])
    figure, axes = plt.subplots(1, 2, figsize=(PAGE, 3.0))
    for ax, (band, g) in zip(axes, d.groupby("band")):
        for all_four, colour, marker, label in ((True, BLUE, "o", "played all four Grand Slams"),
                                                (False, ORANGE, "^", "played fewer")):
            s = g[g.real_main_slams.eq(4) == all_four]
            ax.plot(s.real_score, s.model_score, marker, color=colour, markeredgecolor="white",
                    markeredgewidth=0.5, markersize=5, label=label)
        top = 1.05 * max(g.real_score.max(), g.model_score.max())
        ax.plot([0, top], [0, top], color=GRAY, linewidth=0.8)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_title(f"Ranked {band}")
        ax.set_xlabel("Actual 2025 schedule (yardstick points)")
    axes[0].set_ylabel("Model plan (yardstick points)")
    axes[0].legend(loc="lower right")
    save(figure, "evaluation_2025")


def graphical_abstract():
    """One picture, three columns: the problem (a plan on the map), the method, the result. Blue marks the model."""
    plans = pd.read_csv(ROOT / "reports/plans.csv")
    best = plans[plans.method == "milp"].set_index(["rank", "required", "budget"]).points
    plans["ok"] = plans.points >= [best[k] - 1e-6 for k in zip(plans["rank"], plans.required, plans.budget)]
    hit = plans.groupby("method").ok.agg(["sum", "size"])
    summary = pd.read_csv(ROOT / "reports/evaluation_summary.csv").set_index(["variant", "measure"])
    players = pd.read_csv(ROOT / "reports/evaluation_players.csv").dropna(subset=["model_score"])
    ink, soft, light = "#222222", "#777777", "#c9c9c9"
    figure = plt.figure(figsize=(PAGE, 3.0))
    for x, head, line in ((0.02, "Problem", "Which tournaments should a\nplayer ranked 31-100 enter?"),
                          (0.37, "Method", "A 0-1 integer program,\nsolved exactly"),
                          (0.70, "Result", "Model plan vs. real 2025\nseason, same budget")):
        figure.text(x, 0.93, head, fontsize=8, color=soft, va="center")
        figure.text(x, 0.84, line, fontsize=10, color=ink, va="center", fontweight="bold", linespacing=1.3)
    # problem: the plan of rank 45 with 60 000 USD
    ax = figure.add_axes([0.02, 0.18, 0.31, 0.50])
    keys = pd.read_csv(ROOT / "reports/exp_ranks.csv").query("rank == 45 and budget == 60000").route.iat[0].split("; ")
    p = load_problem(45, 60_000)
    plan = [i for i, k in enumerate(p.events.key) if k in keys]
    for ring in land_rings():
        ax.fill(*zip(*ring), color="#ececec", linewidth=0)
    lat, lon = zip(*p.stops(plan))
    ax.plot(lon, lat, color=BLUE, linewidth=0.9, alpha=0.8)
    ax.plot([x for _, x in {p.place(i) for i in plan}], [y for y, _ in {p.place(i) for i in plan}], "o", color=BLUE,
            markersize=3.5)
    ax.plot(p.home[1], p.home[0], "s", color=ink, markersize=4.5)
    ax.set_xlim(-130, 160)
    ax.set_ylim(-45, 65)
    ax.set_aspect(1.0)
    ax.axis("off")
    figure.text(0.02, 0.12, "one plan in blue, home in black", fontsize=7, color=soft)
    # method: how many plans reach the optimum
    ax = figure.add_axes([0.37, 0.18, 0.29, 0.50])
    for y, (name, key) in zip((2, 1, 0), (("Exact (MILP)", "milp"), ("Annealing", "anneal"), ("Greedy", "greedy"))):
        k, n = hit.loc[key]
        ax.barh(y, 100 * k / n, color=BLUE if key == "milp" else light, height=0.55)
        ax.text(100 * k / n + 3, y, f"{k}/{n}", va="center", fontsize=8, color=ink)
        ax.text(-3, y, name, va="center", ha="right", fontsize=8, color=ink)
    ax.set_xlim(-55, 130)
    ax.set_ylim(-0.5, 2.5)
    ax.axis("off")
    figure.text(0.37, 0.12, "plans that reach the optimum", fontsize=7, color=soft)
    # result: how often the model plan scores higher than the real season
    ax = figure.add_axes([0.70, 0.18, 0.29, 0.50])
    for y, band in zip((1.6, 0.4), sorted(players.band.unique())):
        n = len(players[players.band == band])
        k, coarse = (int(summary.loc[(v, "model_higher_score"), band]) for v in ("base", "no_strength_split"))
        ax.barh(y, 100 * k / n, color=BLUE, height=0.55)
        ax.plot(100 * coarse / n, y, "D", color="white", markeredgecolor=ink, markersize=5, zorder=3)
        ax.text(100 * max(k, coarse) / n + 8, y, f"{k}/{n}", va="center", fontsize=8, color=ink)
        ax.text(-3, y, f"Ranks {band}", va="center", ha="right", fontsize=8, color=ink)
    ax.set_xlim(-55, 130)
    ax.set_ylim(-0.3, 2.2)
    ax.axis("off")
    figure.text(0.70, 0.12, "players with a higher model score;\ndiamond: with a coarser yardstick", fontsize=7,
                color=soft, va="top")
    figure.text(0.02, 0.02, "The optimizer is exact; the weak link is the expected points it relies on.", fontsize=8.5,
                color=ink)
    figure.savefig(OUT / "graphical_abstract.pdf", metadata={"CreationDate": None})
    figure.savefig(OUT / "graphical_abstract.png", dpi=300)
    plt.close(figure)
    print("-> reports/figures/graphical_abstract.pdf")

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    budget_curve()
    sensitivity()
    if (ROOT / "reports/scaling.csv").exists():  # written by `make scaling`, not by `make all`
        scaling()
    evaluation()
    tradeoff()
    route_example()
    graphical_abstract()
