"""Smoke tests: runs the app without a browser."""

import re
import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from pdepinn.app import logic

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


def text(app: AppTest) -> str:
    return "\n".join(element.value for element in [*app.title, *app.markdown, *app.caption])


def iterations(app: AppTest) -> dict[str, int]:
    """The iterations that the page names, as {solver: number}."""
    found = re.findall(r"(CG|Jacobi) needs ([\d,]+) iteration", text(app))
    return {name: int(number.replace(",", "")) for name, number in found}


def test_opens_with_a_finished_race(app):
    assert not app.exception
    assert not app.warning
    assert app.title[0].value.startswith("CG solves it in ")
    assert "Jacobi" in app.title[0].value  # the PINN has not run yet
    found = iterations(app)
    assert found["Jacobi"] >= 10 * found["CG"] > 0


def test_jacobi_finishes_at_its_cap(app):
    app.slider(key="n").set_value(127).run()
    assert not app.exception
    assert not app.warning
    assert iterations(app)["Jacobi"] > 50_000


def test_only_cg_runs_above_the_jacobi_cap(app):
    app.slider(key="n").set_value(255).run()
    assert not app.exception
    assert "Jacobi" not in app.title[0].value
    assert "Jacobi" not in iterations(app)
    assert any("127" in info.value for info in app.info)


@pytest.mark.parametrize("problem", ["sine", "poly", "mixed"])
def test_all_problems(app, problem):
    app.selectbox(key="problem").set_value(problem).run()
    assert not app.exception
    assert not app.warning


def test_results_survive_other_widgets(app):
    before = app.title[0].value
    (frame,) = (s for s in app.select_slider if s.label.startswith("Watch both solvers"))
    frame.set_value(1).run()
    assert not app.exception
    app.segmented_control(key="surface-field").set_value("error").run()
    assert not app.exception
    assert app.title[0].value == before


def test_rtol_is_used(app):
    before = iterations(app)
    app.selectbox(key="rtol").set_value(1e-4).run()
    assert iterations(app)["CG"] < before["CG"]


# With whatever is in results/ now.
def test_entry_point():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value.startswith("CG solves it in ")


def test_without_results(app):
    assert app.button(key="race").label == "Start the race"
    assert "Error against time" not in [header.value for header in app.header]
    assert "PINN" not in app.segmented_control(key="surface-method").options


def test_shows_the_comparison(app_with_results):
    app = app_with_results
    app.selectbox(key="problem").set_value("sine").run()
    assert not app.exception
    assert app.title[0].value.endswith("The PINN trains for 0.86 s.")
    assert "Error against time" in [header.value for header in app.header]
    assert "is at least as accurate and" in text(app)
    assert "PINN" in app.segmented_control(key="surface-method").options


# The saved PINN and the live solve ran on different computers, so their times cannot be divided.
def test_speedup_is_the_measured_one(app_with_results):
    app = app_with_results
    app.selectbox(key="problem").set_value("sine").run()
    introduction, *_, chart = [m.value for m in app.markdown if "times faster" in m.value]
    assert chart in introduction
    for n in (15, 255):
        app.slider(key="n").set_value(n).run()
        assert not app.exception
        assert [m.value for m in app.markdown if "times faster" in m.value][0] == introduction


# Where CG is as accurate as the best PINN of the comparison on mixed.
def test_opens_on_the_grid_of_the_comparison(app):
    assert app.selectbox(key="problem").value == "mixed"
    assert app.slider(key="n").value == 127


def test_problem_without_a_comparison(app_with_results):
    app = app_with_results
    app.selectbox(key="problem").set_value("poly").run()
    assert not app.exception
    assert any("sine" in info.value for info in app.info)


def test_race_trains_a_pinn(app):
    app.select_slider(key="steps").set_value(500)
    app.select_slider(key="width").set_value(8)
    app.button(key="race").click().run()
    assert not app.exception
    title = app.title[0].value
    assert "The PINN trains for " in title
    # It stays when another widget is used, and belongs to its problem only.
    app.segmented_control(key="surface-method").set_value("pinn").run()
    assert not app.exception
    assert app.title[0].value == title
    app.selectbox(key="problem").set_value("sine").run()
    assert not app.exception
    assert "PINN" not in app.title[0].value


def test_choices_are_within_the_caps(app):
    assert int(max(app.select_slider(key="width").options, key=int)) == logic.LIVE_CAPS["width"]
    steps = [int(option.replace(",", "")) for option in app.select_slider(key="steps").options]
    assert max(steps) == logic.LIVE_CAPS["adam_steps"]
    assert app.slider(key="n").max == logic.MAX_N["cg"]


# cg and pinn are the largest errors of both methods.
@pytest.mark.parametrize(
    "cg, pinn, expected",
    [
        (1e-6, 1.9e-6, "about equally accurate"),
        (1e-6, 3e-5, "30 times larger"),
        (3e-5, 1e-6, "30 times smaller"),
        (0.0, 1e-5, "far less accurate"),
    ],
)
def test_verdict(cg, pinn, expected):
    from pdepinn.app.explorer import verdict

    sentence = verdict(cg_error=cg, pinn_error=pinn, cg_time=0.0015, pinn_time=24)
    assert expected in sentence
    assert "**20,000 times faster**" in sentence
