"""Smoke tests: runs the app without a browser."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import pdepinn.app

EXPLORER = Path(pdepinn.app.__file__).parent / "explorer.py"


@pytest.fixture
def app() -> AppTest:
    return AppTest.from_file(EXPLORER, default_timeout=60).run()


def press_run(app: AppTest) -> dict[str, str]:
    """Press Run and return the cards as {label: value}."""
    app.sidebar.button[0].click().run()
    assert not app.exception
    return {card.label: card.value for card in app.metric}


def as_int(text: str) -> int:
    return int(text.replace(",", ""))


def test_loads_with_defaults(app):
    assert not app.exception
    assert not app.metric  # nothing has been solved yet
    assert app.slider(key="n").value == 63


def test_run_shows_result_cards(app):
    cards = press_run(app)
    assert as_int(cards["Jacobi iterations"]) >= 10 * as_int(cards["CG iterations"]) > 0
    assert cards["Converged"] == "yes"
    assert not app.warning


def test_jacobi_finishes_at_its_cap(app):
    app.radio(key="solver").set_value("jacobi").run()
    app.slider(key="n").set_value(127).run()
    cards = press_run(app)
    assert as_int(cards["Iterations"]) > 50_000
    assert cards["Converged"] == "yes"
    assert not app.warning


def test_choosing_jacobi_lowers_n_to_its_cap(app):
    app.slider(key="n").set_value(255).run()
    app.radio(key="solver").set_value("jacobi").run()
    assert not app.exception
    assert app.slider(key="n").value == app.slider(key="n").max == 127


def test_comparison_stays_below_the_jacobi_cap(app):
    app.slider(key="n").set_value(255).run()
    assert "Jacobi iterations" in press_run(app)
    assert "n = 127" in app.info[0].value


def test_results_survive_other_widgets(app):
    before = press_run(app)
    app.select_slider[0].set_value(1).run()
    assert not app.exception
    app.selectbox(key="problem").set_value("poly").run()
    assert not app.exception
    after = {card.label: card.value for card in app.metric}
    assert after["Jacobi iterations"] == before["Jacobi iterations"]


def test_rtol_is_used(app):
    before = press_run(app)
    app.sidebar.selectbox[0].set_value(1e-4)
    assert as_int(press_run(app)["CG iterations"]) < as_int(before["CG iterations"])


# Two digits of 99.7 ms would be "1e+02 ms".
@pytest.mark.parametrize(
    "seconds, expected",
    [(0.0123, "12 ms"), (0.0994, "99 ms"), (0.0995, "0.10 s"), (0.0997, "0.10 s"), (1, "1.00 s")],
)
def test_format_time(seconds, expected):
    from pdepinn.app.explorer import format_time  # importing it also runs the app once

    assert format_time(seconds) == expected
