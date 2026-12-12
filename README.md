# ATP Tour Route Optimization

Which tournaments should a professional tennis player enter in a season, given a limited travel budget?

This project plans the 2025 ATP season of a single player ranked 31–100. It picks the tournament route that maximizes **expected ranking points** while respecting the budget, the calendar, fatigue and the ATP ranking rules. It is a term project for an Optimization Theory and Applications course.

Planning uses only information from 2022–2024 plus the pre-season 2025 calendar and rules. 2025 results are used only to evaluate the plans.

## Model

The season is a directed acyclic graph: nodes are tournaments, and an arc `i → j` exists when `j` starts after `i` ends. A route is a path from the start of the season to its end. The problem is solved as a 0-1 integer linear program.

**Variables:** `x_i = 1` if tournament `i` is played, `y_ij = 1` if the player travels from `i` directly to `j`, `u_i = 1` if the result of Masters `i` is replaced, `w_j = 1` if "other" result `j` is one that counts, `v_j = 1` if result `j` replaces a Masters result.

**Objective (two stages):**
1. maximize the expected ranking points that count: `r_i x_i` for mandatory results, `r_j w_j` for "other" results, minus `r_i u_i`;
2. among the plans with that value, minimize the total cost.

**Constraints:**
| Constraint | Meaning |
|---|---|
| Path flow | the chosen tournaments form one route, so no two overlap |
| Budget | travel on the arcs plus lodging at the tournaments is at most `B` |
| Returns home | an arc with 3 or more free weeks is priced as a flight home and out again |
| Required events | Grand Slams the player can enter directly are played |
| Fatigue | at most `L` weeks played in any `L + 1` consecutive weeks |
| Counting limit | any number of events may be played, but at most `7 + n` "other" results count, not counting the replacing ones; `n` is the number of mandatory events without direct entry (9.03.B). A result that does not count can still make the route cheaper by avoiding a return home |
| Replacement | up to 3 mandatory Masters 1000 results may be replaced by a 500 or 250 result achieved later (9.03.B) |
| Entry | direct acceptance if the ranking reaches last season's cut-off, otherwise through qualifying |

**Expected points `r_i`:** average points earned in 2022–2024 by players of the same ranking band (31–60 or 61–100) at tournaments of the same group (category and draw size; 250s and 500s also split into strong and weak fields). Direct entry and the qualifying route are estimated separately, and the qualifying value is capped at the direct one.

### Assumptions

These are assumptions, not data. The sensitivity experiment varies them.

| Parameter | Value |
|---|---|
| Travel, per leg (player and coach) | 400 USD + 0.20 USD/km; 0 within the same city |
| Lodging | 2,000 USD per tournament week |
| Returning home | after 3 or more free weeks between two events |
| Qualifying | Grand Slams: one extra week; other events: 2 extra nights |
| Maximum consecutive weeks `L` | 4 |
| Home city | Madrid (in the evaluation, the capital of the player's country) |

Optional scenario limits, off by default: number of tournaments, kilometres flown, time zones crossed between back-to-back events (jet lag, read off longitudes), and a points factor for a favourite surface. The surface factor is an input and not an estimate: a player's surface edge in 2022–2023 shows no clear carry-over to 2024 (correlation 0.04 over 74 player-surface pairs, only one of them on grass: a small and noisy check, not evidence that there is no surface skill). Injury is not estimated either: the share of matches lost by retiring shows no steady rise with weeks played in a row (1.7% after a free week, 1.0% after two or three), the longer streaks are too few to read, and players who are hurt rest, which hides the effect. Both checks are in `src.evaluation.diagnostics` and see tour-level events only.

## Methods

| Method | Description |
|---|---|
| Exact MILP | [HiGHS](https://highs.dev/) solver, two-stage; also provides the LP relaxation and the budget shadow price |
| Greedy | repeatedly adds the feasible event with the most points per extra dollar |
| Simulated annealing | add, remove and swap moves over feasible plans, starting from the greedy plan |

Every plan is checked by an independent feasibility function (`Problem.violations`).

## Results

**Method comparison** (59 tournaments, 14 scenarios): the MILP solves every case to optimality with a median time of about 0.4 s. Greedy reaches the optimum in 2 of 14 (mean gap 4.6%, worst 12.0%). Simulated annealing reaches it in 107 of 140 runs (mean gap 0.53%, worst 4.3%). Both heuristics are simple baselines: greedy gives up when the required events alone exceed the budget (and annealing, which starts from it, with it), and annealing only adds, removes or swaps one event.

**Scaling** (synthetic instances, 60–1000 tournaments, 3 per size): the MILP is optimal on every instance up to 500 tournaments (median 22 s). At 1000 it hits the 60 s limit on two of three instances, up to 1.22% below its upper bound (median time 77 s, including about 11 s of model building). Neither heuristic beat the MILP in any of the 210 runs; their median gap to the bound is 4.2–6.5% at 500 and 1000 tournaments.

![Solve time and optimality gap against instance size](reports/figures/scaling.png)

**Budget:** the curve below shows expected points against the budget, with Grand Slams required and with mandatory Masters 1000 events also required.

![Expected points against budget](reports/figures/budget_curve.png)

**Distance:** each point is the most points under a cap on kilometres, and the shortest such plan (ε-constraint method). At a 60,000 USD budget the last kilometres buy little: for rank 45, flying 52,000 km instead of 59,700 keeps 648 of 693 points.

![Expected points against distance flown](reports/figures/tradeoff.png)

**Scenarios** (60,000 USD, ranks 45 and 80): the lodging price matters most (−30% gives about +18% points, +30% gives −12 to −13%). Limiting the season to 10 tournaments costs about 24%, at most 2 consecutive weeks costs 2–5%, and the jet lag limit at most 1.1%, although the route can change a lot.

**Uncertainty and injury** (Monte Carlo, 2,000 seasons; results drawn from 2022–2024): planning as if two more results counted raises the mean counted points by about 5%, also with no injury at all: the plan changes its mix (for these two players, one two-week Masters gives way to two smaller events) and spends the remaining budget, and the best results of more independent draws are higher. An assumed 5% injury risk per week played (3 weeks out) lowers the mean by about 11%. Results are drawn independently, so the spread is probably too narrow and the gain from the extra events probably too high. Planning again after every tournament (150 seasons, `make replan`) gains about as much as the insurance: rank 45 723 points fixed, 746 insured, 744 re-planned, 759 both; rank 80 484, 514, 514, 514. The gap between the last three is within the noise.

**Comparison with real 2025 schedules:** each model plan gets the same budget as the player's real route. Both are scored with 2025 group averages.

| Ranking band | Players with a model plan | Model scores higher | Median score, real / model |
|---|---|---|---|
| 31–60 | 30 of 30 | 25 | 921 / 950 |
| 61–100 | 37 of 40 | 7 | 548 / 503 |

Read this with care:
- For ranks 31–60 the result depends on the yardstick: if the 2025 yardstick does not split 250s and 500s by field strength (the model's plans stay the same), the model is higher for only 11 of 30.
- For ranks 61–100 the model is behind. Among the 24 players who played all four Grand Slams it beats none.
- Real schedules include only tour-level events, so a long gap that was filled with a Challenger is priced as a return home. This also raises the budget the model is given; without the return-home rule the model is higher for 26 of 30 and 6 of 37.
- The scores are group averages, not match outcomes. The comparison does not show what a player would have earned by following a plan.

## Running the project

Requires Python 3.9–3.13 (the pinned `numpy` does not support 3.14). Developed with Python 3.9 on macOS.

1. Install:
   ```sh
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
   ```
2. Download the raw data with the commands in [data/README.md](data/README.md). It is not part of this repository, and the next steps fail without it.
3. Reproduce the results (about 15 minutes):
   ```sh
   make all
   ```
4. Run the tests:
   ```sh
   make test
   ```
5. Optional, the re-planning experiment (about 35 minutes):
   ```sh
   make replan
   ```
6. Optional, the scaling experiment (about 45 minutes; times depend on the machine):
   ```sh
   make scaling
   ```

### Try one player

```sh
make demo RANK=45 BUDGET=60000
make demo RANK=80 BUDGET=45000 HOME_CITY="Buenos Aires"
```

It prints the itinerary (week, tournament, entry route, expected points, travel and lodging cost) and writes two maps: `reports/demo/route.png` and `reports/demo/route.html` (offline; hover, zoom, drag).

Compare a studied player's real 2025 season with the model plan for the same money and home, or add scenario limits:

```sh
make demo PLAYER="Zhizhen Zhang"
# the comparison to quote is the last line: both seasons scored with 2025 group averages
make demo ARGS="--max-events 10 --max-zones 3 --surface Clay"
```

`python -m src.demo --help` lists the options.

![Route for a player ranked 45 with a 60,000 USD budget](reports/figures/route_map.png)

### In the browser

```sh
make ui
```

Opens at http://localhost:8501 and runs only on your computer. It has three views:

- **Plan a season:** ranking, budget, home city and scenario options; route map and itinerary. A button computes what each tournament is worth: the points lost if you skip one in the plan, or the points and money it costs to add one outside it (one more solve per tournament, about 45 seconds).
- **Model against reality:** a studied player's real 2025 season next to the model plan, with the 2025 scores and the tournaments that differ.
- **How reliable is it?:** the results over all studied players and how well the 2022–2024 expectations held in 2025.

The legs on the map are drawn as arcs for readability; they are not flight paths.

### What produces what

| Module (`python -m ...`) | Output |
|---|---|
| `src.data.tournaments` | `data/processed/tournaments.csv` |
| `src.features.expected_points` | `data/processed/expected_points.csv` |
| `src.optimization.solvers` | `reports/plans.csv` (method comparison), `reports/timings.csv` (local only) |
| `src.evaluation.season_2025` | `reports/evaluation_*.csv` |
| `src.evaluation.experiments` | `reports/exp_*.csv` (budget, LP relaxation, sensitivity, field strength, ranking, distance) |
| `src.evaluation.uncertainty` | `reports/exp_uncertainty.csv` |
| `src.evaluation.replanning` (`make replan`, about 35 minutes) | `reports/exp_replanning.csv` (fixed plan, insured plan, re-planning after each tournament, and both together) |
| `src.evaluation.tournament_values` | `reports/exp_tournament_values.csv` (value of each tournament, rank 45, 60,000 USD) |
| `src.evaluation.diagnostics` | `reports/diag_*.csv` (surface persistence, retirements) |
| `src.evaluation.scaling` | `reports/scaling.csv` |
| `src.visualization.figures` | `reports/figures/` |

## Repository layout

```
data/manual/      hand-typed 2025 calendar, point tables, city coordinates
data/processed/   tournament table and expected points
data/raw/         downloaded data (not committed)
src/data/         calendar and player selection
src/features/     expected points and entry cut-offs
src/optimization/ problem definition and solvers
src/evaluation/   2025 comparison and experiments
src/visualization/ figures and the HTML map
tests/            unit and cross-checks, including brute force against the MILP
reports/          result tables and figures
```

## Limitations

- Expected points are band averages; a player's form and surface skill are not estimated (a favourite surface can be given as an input).
- The optimization is deterministic. The value of extra tournaments as insurance appears only in the simulation, not in the objective.
- The simulation draws results independently, and for qualifying entries it is not capped at direct entry as planning is.
- Replacements are chosen from expected points; in reality they are picked after the results are known.
- Travel and lodging costs are assumptions, and planned points are sensitive to the lodging price.
- Splitting 250s and 500s by field strength strongly affects which events are chosen.
- Injury, jet lag and surface skill enter only as assumed scenarios. Wild cards for the player and personal preferences are ignored.
- Challenger events are not part of the calendar.
- Defending points from the previous season is not modeled (a limitation also noted by Meier, 2025). It does not change which plan earns the most points in 2025, but the ranking during the year, and with it entry, is held at the season-start value.
- The model is evaluated on one season.

## Related work and tools

- M. Meier, [*Optimizing a Professional Tennis Player's Tournament Schedule*](https://ulb-dok.uibk.ac.at/download/pdf/12259338.pdf), master's thesis, University of Innsbruck, 2025. It studies the same decision with a similar route formulation, a weighted travel-distance objective and winner's points. This project differs in the money budget, band-based expected points, entry and counting rules, and the players studied. The route map, itinerary table, distance comparison, point-defence limitation, distance trade-off, tournament cap, rest scenario, real-versus-model view and interactive map follow ideas in that thesis; the implementation is our own.
- Q. Huangfu and J. A. J. Hall, "Parallelizing the dual revised simplex method", *Mathematical Programming Computation*, 2018 (HiGHS).
- S. Kirkpatrick, C. D. Gelatt and M. P. Vecchi, "Optimization by simulated annealing", *Science*, 1983.
- Y. Y. Haimes, L. S. Lasdon and D. A. Wismer, *IEEE Transactions on Systems, Man, and Cybernetics*, 1971 (ε-constraint method).
- N. Metropolis and S. Ulam, "The Monte Carlo method", *Journal of the American Statistical Association*, 1949.
- G. B. Dantzig, "Discrete-variable extremum problems", *Operations Research*, 1957 (value-per-cost ratio rule).
- C. C. Robusto, "The cosine-haversine formula", *The American Mathematical Monthly*, 1957.
- P. Jaccard, "The distribution of the flora in the alpine zone", *New Phytologist*, 1912 (Jaccard index).
- C. Spearman, "The proof and measurement of association between two things", *The American Journal of Psychology*, 1904.
- Built with NumPy, pandas, Matplotlib, Streamlit, Altair and pytest. The full reference list is in `paper/references.bib`.

## Attribution and license

Match and ranking data: [Jeff Sackmann / Tennis Abstract](https://github.com/JeffSackmann), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), taken from the archival mirror [Aneeshers/tennis-sackmann-archive](https://github.com/Aneeshers/tennis-sackmann-archive). The derived `data/processed/expected_points.csv` is shared under the same license.

The calendar, point tables and rules come from ATP Tour documents, which are not redistributed here. Map outlines: [Natural Earth](https://www.naturalearthdata.com), public domain. City coordinates were checked against the [Open-Meteo geocoding service](https://open-meteo.com/en/docs/geocoding-api), based on [GeoNames](https://www.geonames.org) (CC BY 4.0).

The whole project (code and results) is licensed under CC BY-NC-SA 4.0; see [LICENSE](LICENSE). Non-commercial use only.
