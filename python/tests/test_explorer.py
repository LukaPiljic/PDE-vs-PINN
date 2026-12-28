"""Smoke tests: runs the app without a browser."""

import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from pdepinn.app import logic
from pdepinn.app.explorer import format_time

APP = Path(__file__).parents[1] / "streamlit_app.py"
DATA = Path(__file__).parent / "data"


def script(results):
    from pathlib import Path

    from pdepinn.app import explorer

    explorer.main(Path(results))


def open_app(results: Path) -> AppTest:
    return AppTest.from_function(script, default_timeout=60, args=(str(results),)).run()


@pytest.fixture
def app(tmp_path) -> AppTest:
    """The app without saved results, so that the tests do not depend on what is in results/."""
    return open_app(tmp_path)


@pytest.fixture
def app_with_results(tmp_path) -> AppTest:
    """The app with a small comparison on sine, and one saved PINN."""
    # The same columns as in a real results.csv, because both programs write them.
    comparison = tmp_path / "laptop" / "2026-01-01" / "m4"
    shutil.copytree(DATA / "comparison", comparison)
    return open_app(tmp_path)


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


# With whatever is in results/ now.
def test_entry_point():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Compare solvers", "Solution & error", "PINN vs FD"]


def test_pinn_tab_without_results(app):
    assert any("not here yet" in info.value for info in app.info)
    assert app.button(key="train")


def test_pinn_tab_shows_the_comparison(app_with_results):
    app = app_with_results
    assert not app.exception
    assert any("times faster" in text.value for text in app.markdown)
    cards = {card.label: card.value for card in app.metric}
    assert cards["PINN training time"] == "0.86 s"
    assert cards["CG solve time"].endswith("ms")
    assert cards["PINN largest error"] == "8.80e-02"


def test_live_training(app):
    app.select_slider(key="live-steps").set_value(500)
    app.select_slider(key="live-width").set_value(8)
    app.button(key="train").click().run()
    assert not app.exception
    cards = {card.label: card.value for card in app.metric}
    assert {"PINN training time", "CG solve time"} <= set(cards)
    # The result stays when another widget is used.
    app.sidebar.selectbox[0].set_value(1e-4).run()
    assert {card.label: card.value for card in app.metric} == cards


def test_live_choices_are_within_the_caps(app):
    assert (
        int(max(app.select_slider(key="live-width").options, key=int)) == logic.LIVE_CAPS["width"]
    )
    steps = [int(option.replace(",", "")) for option in app.select_slider(key="live-steps").options]
    assert max(steps) == logic.LIVE_CAPS["adam_steps"]


# Two digits of 99.7 ms would be "1e+02 ms".
@pytest.mark.parametrize(
    "seconds, expected",
    [(0.0123, "12 ms"), (0.0994, "99 ms"), (0.0995, "0.10 s"), (0.0997, "0.10 s"), (1, "1.00 s")],
)
def test_format_time(seconds, expected):
    assert format_time(seconds) == expected
