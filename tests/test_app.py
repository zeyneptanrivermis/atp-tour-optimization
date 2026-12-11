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
    at.radio[0].set_value("Model against reality").run()
    assert not at.exception and {"Real season, 2025 score", "Model plan, 2025 score"} <= set(metrics(at)) and len(at.dataframe) == 2
    at.sidebar.checkbox[0].check().run()
    assert not at.exception and "Real season, 2025 score" not in metrics(at)


def test_reliability_view_reports_both_bands_from_the_result_files():
    at = app()
    at.radio[0].set_value("How reliable is it?").run()
    assert not at.exception
    values = [m.value for m in at.metric]
    assert "25 of 30" in values and "7 of 37" in values


def test_tournament_values_wait_for_the_button_then_show_every_event():
    at = app()
    assert not at.exception and not at.dataframe[1:]  # only the itinerary table before the click
    at.button[0].click().run()
    assert not at.exception and len(at.dataframe) == 2 and len(at.dataframe[1].value) > 50
    at.run()  # any other click: the table stays, and is not solved again
    assert not at.exception and len(at.dataframe) == 2
