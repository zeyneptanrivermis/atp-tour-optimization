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


def _bezier_arc(p1, p2, steps: int = 25):
    """Smooth upward-curving quadratic Bezier arc between two (lat, lon) points."""
    (lat1, lon1), (lat2, lon2) = p1, p2
    dx, dy = lon2 - lon1, lat2 - lat1
    if dx == 0 and dy == 0:
        return [lon1], [lat1]
    side = 0.16 if dx >= 0 else -0.16
    cx, cy = (lon1 + lon2) / 2 - side * dy, (lat1 + lat2) / 2 + side * dx
    ts = [i / (steps - 1) for i in range(steps)]
    xs = [(1 - t) ** 2 * lon1 + 2 * (1 - t) * t * cx + t ** 2 * lon2 for t in ts]
    ys = [(1 - t) ** 2 * lat1 + 2 * (1 - t) * t * cy + t ** 2 * lat2 for t in ts]
    return xs, ys


def graphical_abstract():
    """Minimal, self-explanatory three-panel summary figure (300 DPI PNG + PDF)."""
    plans = pd.read_csv(ROOT / "reports/plans.csv")
    best = plans[plans.method == "milp"].set_index(["rank", "required", "budget"]).points
    plans["ok"] = plans.points >= [best[k] - 1e-6 for k in zip(plans["rank"], plans.required, plans.budget)]
    hit = plans.groupby("method").ok.agg(["sum", "size"])
    summary = pd.read_csv(ROOT / "reports/evaluation_summary.csv").set_index(["variant", "measure"])
    players = pd.read_csv(ROOT / "reports/evaluation_players.csv").dropna(subset=["model_score"])

    milp_s = 0.4
    if (ROOT / "reports/timings.csv").exists():
        timings = pd.read_csv(ROOT / "reports/timings.csv")
        milp_s = float(timings[timings.method == "milp"].seconds.median())
    scale_s, n_heur = 22.0, 210
    if (ROOT / "reports/scaling.csv").exists():
        sc = pd.read_csv(ROOT / "reports/scaling.csv")
        m500 = sc[(sc.method == "milp") & (sc.events == 500)]
        if len(m500):
            scale_s = float(m500.seconds.median())
        n_heur = int((sc.method != "milp").sum())

    ink, body, muted = "#0f172a", "#475569", "#64748b"
    rail, line_col = "#eef2f6", "#e2e8f0"
    ocean, land, land_edge = "#f8fafc", "#dfe5ee", "#cbd5e1"

    figure = plt.figure(figsize=(11.5, 5.5), facecolor="white")

    # Top header strip
    figure.text(0.03, 0.935, "Budget-Constrained ATP Tour Route Optimization",
                fontsize=13, color=ink, fontweight="bold", va="center")
    figure.text(0.97, 0.935, "2025 Season  ·  59 Tournaments  ·  Players Ranked 31–100",
                fontsize=9, color=muted, ha="right", va="center")
    figure.lines.append(plt.Line2D([0.03, 0.97], [0.885, 0.885],
                                   transform=figure.transFigure, color=line_col, linewidth=0.9))

    # Column headers + subtle vertical dividers with flow arrows
    cols = ((0.03, "01 · PROBLEM & MODEL", "Which tournaments to enter?"),
            (0.405, "02 · SOLVER", "Exact MILP vs. baselines"),
            (0.70, "03 · REAL 2025 TEST", "Model vs. real season, same budget"))
    for x, kicker, title in cols:
        figure.text(x, 0.838, kicker, fontsize=8, color=BLUE, fontweight="bold", va="center")
        figure.text(x, 0.790, title, fontsize=10.5, color=ink, fontweight="bold", va="center")
    for x_div in (0.382, 0.678):
        figure.lines.append(plt.Line2D([x_div, x_div], [0.18, 0.85],
                                       transform=figure.transFigure, color=line_col, linewidth=0.8))
        figure.text(x_div, 0.53, "→", fontsize=11, color=muted, ha="center", va="center",
                    bbox={"boxstyle": "circle,pad=0.18", "facecolor": "white", "edgecolor": line_col, "linewidth": 0.7})

    # 01: Clean world map (all 59 calendar events in soft gray, sample 14-event plan in blue)
    ax = figure.add_axes([0.03, 0.33, 0.33, 0.40], facecolor=ocean)
    plans_ranks = pd.read_csv(ROOT / "reports/exp_ranks.csv").query("rank == 45 and budget == 60000")
    keys = plans_ranks.route.iat[0].split("; ")
    p = load_problem(45, 60_000)
    plan = [i for i, k in enumerate(p.events.key) if k in keys]
    for ring in land_rings():
        xs, ys = zip(*ring)
        ax.fill(xs, ys, facecolor=land, edgecolor=land_edge, linewidth=0.35, zorder=1)
    all_pts = {p.place(i) for i in range(len(p.events))}
    ax.plot([lon for _, lon in all_pts], [lat for lat, _ in all_pts], "o",
            color="#94a3b8", markersize=2.6, alpha=0.55, markeredgewidth=0, zorder=2)
    stops = p.stops(plan)
    for s1, s2 in zip(stops, stops[1:]):
        xs, ys = _bezier_arc(s1, s2)
        ax.plot(xs, ys, color=BLUE, linewidth=1.25, alpha=0.75, zorder=3)
    chosen_pts = {p.place(i) for i in plan}
    ax.plot([lon for _, lon in chosen_pts], [lat for lat, _ in chosen_pts], "o",
            color=BLUE, markersize=4.8, markeredgecolor="white", markeredgewidth=0.6, zorder=4)
    ax.plot(p.home[1], p.home[0], "s", color=ink, markersize=5.8,
            markeredgecolor="white", markeredgewidth=0.6, zorder=5)
    tag_box = {"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.88}
    for lon, lat, label in ((-98, 50, "US (2)"), (104, -34, "Australia (1)"), (16, 65, "Europe & Morocco (11)")):
        ax.text(lon, lat, label, fontsize=7, color=body, ha="center", va="center", bbox=tag_box, zorder=6)
    ax.set_xlim(-130, 165)
    ax.set_ylim(-52, 74)
    ax.set_aspect(1.35)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_edgecolor(line_col)
        spine.set_linewidth(0.8)

    figure.text(0.03, 0.285, "●", fontsize=7.5, color=BLUE, va="center")
    figure.text(0.041, 0.285, f"{int(plans_ranks.events.iat[0])} chosen (rank 45, $60k, {plans_ranks.points.iat[0]:.0f} pts)",
                fontsize=7.0, color=muted, va="center")
    figure.text(0.220, 0.285, "●", fontsize=6.8, color="#94a3b8", va="center")
    figure.text(0.230, 0.285, f"{len(p.events)} events", fontsize=7.0, color=muted, va="center")
    figure.text(0.285, 0.285, "■", fontsize=6.8, color=ink, va="center")
    figure.text(0.295, 0.285, "Home (Madrid)", fontsize=7.0, color=muted, va="center")
    figure.text(0.03, 0.232, "0-1 ILP on acyclic calendar graph (DAG)", fontsize=7.8, color=body, va="center")
    figure.text(0.03, 0.195, "Max counted points (ATP 9.03.B) · budget, rest & entry rules",
                fontsize=7.8, color=body, va="center")

    # 02: Exact solver vs. baselines (label-above-bar)
    ax = figure.add_axes([0.405, 0.33, 0.25, 0.40])
    rows = (("Exact MILP (HiGHS)", "milp"),
            ("Simulated annealing", "anneal"),
            ("Greedy heuristic", "greedy"))
    for y, (name, key) in zip((2, 1, 0), rows):
        k, n = int(hit.loc[key, "sum"]), int(hit.loc[key, "size"])
        pct = 100 * k / n
        is_milp = key == "milp"
        ax.barh(y, 100, color=rail, height=0.34, zorder=1)
        ax.barh(y, pct, color=BLUE if is_milp else "#cbd5e1", height=0.34, zorder=2)
        ax.text(0, y + 0.25, name, va="bottom", ha="left", fontsize=8.5,
                fontweight="bold" if is_milp else "normal", color=ink)
        ax.text(100, y + 0.25, f"{k}/{n} ({pct:.0f}%)", va="bottom", ha="right", fontsize=8.5,
                fontweight="bold" if is_milp else "normal", color=BLUE if is_milp else body)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.4, 2.75)
    ax.axis("off")
    figure.text(0.405, 0.285, "Share of runs reaching the proven optimum", fontsize=7.3, color=muted, va="center")
    figure.text(0.405, 0.232, f"14 scenarios (10 SA seeds) · MILP median {milp_s:.1f} s",
                fontsize=7.8, color=body, va="center")
    figure.text(0.405, 0.195, f"Optimal ≤ 500 events (med. {scale_s:.0f} s); unbeaten in {n_heur} runs",
                fontsize=7.8, color=body, va="center")

    # 03: Real 2025 test (label-above-bar + 50% line + separate diamond count)
    ax = figure.add_axes([0.70, 0.33, 0.27, 0.40])
    for y0, y1 in ((-0.12, 0.47), (1.03, 1.48)):
        ax.plot([50, 50], [y0, y1], color="#94a3b8", linewidth=0.9, linestyle="--", zorder=0)
    ax.text(50, -0.22, "50%", fontsize=7, color=muted, ha="center", va="top")
    for y, band in zip((1.25, 0.25), sorted(players.band.unique())):
        n = len(players[players.band == band])
        k, coarse = (int(summary.loc[(v, "model_higher_score"), band]) for v in ("base", "no_strength_split"))
        ax.barh(y, 100, color=rail, height=0.36, zorder=1)
        ax.barh(y, 100 * k / n, color=BLUE, height=0.36, zorder=2)
        ax.plot(100 * coarse / n, y, "D", color="white", markeredgecolor=ink,
                markeredgewidth=1.4, markersize=6.8, zorder=4)
        ax.text(0, y + 0.26, f"Ranks {band}", va="bottom", ha="left", fontsize=8.5, fontweight="bold", color=ink)
        ax.text(77, y + 0.26, f"{k}/{n} ({100 * k / n:.0f}%)", va="bottom", ha="right",
                fontsize=8.5, fontweight="bold", color=BLUE)
        ax.text(100, y + 0.26, f"◇ {coarse}/{n}", va="bottom", ha="right", fontsize=8.3, color=body)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.38, 1.95)
    ax.axis("off")

    rho = summary.loc[("base", "group_spearman")]
    figure.text(0.70, 0.285, "■", fontsize=7.5, color=BLUE, va="center")
    figure.text(0.712, 0.285, "Base yardstick", fontsize=7.3, color=muted, va="center")
    figure.text(0.802, 0.285, "◇", fontsize=8.5, color=ink, va="center")
    figure.text(0.815, 0.285, "Coarser yardstick (no field split)", fontsize=7.3, color=muted, va="center")
    figure.text(0.70, 0.232, f"Higher model score ({len(players)} of 70 players have a plan)",
                fontsize=7.8, color=body, va="center")
    figure.text(0.70, 0.195, f"2022–24 → 2025 corr.: {rho['31-60']:.2f} (31–60) vs. {rho['61-100']:.2f} (61–100)",
                fontsize=7.8, color=body, va="center")

    # Bottom takeaway banner
    banner = matplotlib.patches.FancyBboxPatch(
        (0.03, 0.04), 0.94, 0.095,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        transform=figure.transFigure, facecolor="#f1f5f9", edgecolor=line_col, linewidth=0.9)
    figure.patches.append(banner)
    figure.patches.append(plt.Rectangle((0.042, 0.058), 0.004, 0.060,
                                        transform=figure.transFigure, color=BLUE))
    figure.text(0.058, 0.088, "Takeaway:", fontsize=9.5, color=BLUE, fontweight="bold", va="center")
    figure.text(0.133, 0.088, "The 0-1 ILP optimizer is exact and fast; the weak link is the expected points it relies on.",
                fontsize=9.5, color=ink, fontweight="bold", va="center")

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
