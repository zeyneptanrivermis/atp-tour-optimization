from streamlit.testing.v1 import AppTest

from src.optimization.problem import ROOT


def app():
    return AppTest.from_file(str(ROOT / "src/app.py"), default_timeout=90).run()


def metrics(at) -> dict:
    return {m.label: m.value for m in at.metric}


def test_plan_view_shows_a_route_and_explains_a_budget_that_is_too_small():
    at = app()
    assert not at.exception and metrics(at)["Counted expected points"] == "693" and len(at.dataframe) == 1
    # a bare expression in a Streamlit script is printed on the page ("magic")
    assert not any("None" in m.value for m in at.markdown)
    at.sidebar.number_input[0].set_value(1000).run()
    assert not at.exception and "cheapest possible season" in at.warning[0].value and not at.metric


def test_compare_view_quotes_the_2025_scores_only_for_the_plain_plan():
    at = app()
    at.sidebar.radio[0].set_value("Compare with a real 2025 season").run()
    assert not at.exception and {"Real season", "Model plan"} <= set(metrics(at)) and len(at.dataframe) == 2
    at.sidebar.checkbox[0].check().run()
    assert not at.exception and "Real season" not in metrics(at)
