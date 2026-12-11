.PHONY: all test scaling replan demo ui paper slides
PY := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

all:
	$(PY) -m src.data.tournaments
	$(PY) -m src.features.expected_points
	$(PY) -m src.optimization.solvers
	$(PY) -m src.evaluation.season_2025
	$(PY) -m src.evaluation.experiments
	$(PY) -m src.evaluation.uncertainty
	$(PY) -m src.evaluation.tournament_values
	$(PY) -m src.evaluation.diagnostics
	$(PY) -m src.visualization.figures

# four strategies on 150 drawn seasons, about 35 minutes
replan:
	$(PY) -m src.evaluation.replanning

# synthetic scaling experiment, about 45 minutes; times depend on the machine
scaling:
	$(PY) -m src.evaluation.scaling
	$(PY) -m src.visualization.figures

test:
	$(PY) -m pytest tests

# route for one player: make demo RANK=80 BUDGET=45000 HOME_CITY=Miami ARGS="--max-events 10"
# real season next to the model's: make demo PLAYER="First Last"
RANK ?= 45
BUDGET ?= 60000
HOME_CITY ?= Madrid
demo:
	$(PY) -m src.demo $(if $(PLAYER),--player "$(PLAYER)",--rank $(RANK) --budget $(BUDGET) --home "$(HOME_CITY)") $(ARGS)

# the demo in the browser, on this computer only
ui:
	$(PY) -m streamlit run src/app.py

paper:
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex

slides:
	cd presentation && latexmk -pdf -interaction=nonstopmode slides.tex
