# Related Work

**Routing with profits.** Choosing which locations to visit, and in what order, to collect as much value as possible under a travel limit is the orienteering problem [@golden1987]. Surveys cover its variants, solution methods and applications [@vansteenwegen2011; @gunawan2016], and it belongs to the wider family of travelling salesman problems with profits, where not every vertex has to be visited [@feillet2005]. In our problem a tournament is a vertex with a profit, namely its expected ranking points.

**Constrained paths and fixed-time activities.** Tournaments have fixed dates, so travel is possible only forward in time and the underlying graph is acyclic. Our model is therefore a longest path in a directed acyclic graph with side constraints, closely related to shortest path problems with resource constraints [@irnich2005; @pugliese2013]. Here the resources are money, consecutive weeks of play and the number of results that count for the ranking. Selecting non-overlapping activities with fixed start and end times is also the subject of interval scheduling [@kolen2007].

**Scheduling in sport.** Operations research in sport has a large literature on timetabling [@kendall2010], for example the travelling tournament problem, which builds league schedules while limiting team travel [@easton2001]. These models schedule a competition from the organiser's side. We take the side of a single athlete who selects from a calendar that is already fixed.

**Tennis tournament selection.** Du Bois and Heyndels study which factors determine the tournament entry decisions of professional players [@dubois2009]; their work is empirical rather than prescriptive. The closest work to ours is the master's thesis of Meier [@meier2025], which also uses binary variables for the chosen tournaments and for the transitions between them. It maximises ranking points minus a weighted travel distance, limits a season to 18 tournaments, requires at least seven days between events, and compares the results with the 2024 schedules of three top-10 players. It values each tournament at the points awarded to its winner and assumes that the player may enter any event.

We study players ranked 31–100, for whom these two simplifications matter most, and differ in the following ways:

1. Travel and lodging costs in money form a hard budget constraint, instead of a weighted distance penalty.
2. The value of a tournament is the average number of points earned there in earlier seasons by players of the same ranking band, not the winner's points.
3. Entry follows ranking cut-offs, with a separate qualifying route, and results are counted according to the ATP rulebook [@atp2025rulebook], including the replacement of mandatory Masters results.
4. Plans use only information available before the season and are compared with the actual 2025 schedules of 70 players.
5. The effect of uncertain results and injury is examined by Monte Carlo simulation [@metropolis1949], and the trade-off between points and distance, which Meier explores through the penalty weight [@meier2025], by the ε-constraint method [@haimes1971].
6. The exact solution is compared with a greedy rule and simulated annealing [@kirkpatrick1983] on instances of growing size, and the linear relaxation gives a shadow price for the budget.

**Methods and data.** The integer programs are solved with HiGHS [@huangfu2018]. Match and ranking data come from Jeff Sackmann [@sackmann]. We use band averages as expected points; player-specific forecasting models for tennis [@klaassen2003; @kovalchik2016] could replace them and are left as future work.
