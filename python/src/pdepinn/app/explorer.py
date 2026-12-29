"""The solver explorer. Only lays out widgets: logic.py solves and figures.py draws.

python/streamlit_app.py starts it.
"""

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
import streamlit as st

from pdepinn.app import figures, logic
from pdepinn.app.figures import format_time
from pdepinn.report.comparison import best_pinn, matching_fd, summarise
from pdepinn.train import TrainConfig

PROBLEMS = ["mixed", "sine", "poly"]  # mixed first, because sine makes CG look too good
START_N = 127  # where CG is as accurate as the best PINN of the comparison on mixed
RTOLS = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]
CHART_CONFIG = {"displaylogo": False}
# Without scrollZoom, the page would stop scrolling when the mouse reaches the surface.
SURFACE_CONFIG = {**CHART_CONFIG, "scrollZoom": False}

# What the theme cannot do: the width of the page, a title that fits on a phone, dark text on the
# light button of the dark theme, and the bar that shows the colour range of the maps. The browser
# chooses the colour of the button, because the app does not hear at once when the theme changes.
STYLE = """<style>
.stMainBlockContainer { max-width: 1300px; padding-top: 3.5rem; }
.stMainBlockContainer h1 {
  font-size: clamp(2.2rem, 5vw, 3.6rem); line-height: 1.05; text-wrap: balance;
}
.stMainBlockContainer h2 { margin-top: 2.5rem; }
[data-testid="stBaseButton-primary"] { color: light-dark(#ffffff, #0b1730); }
.scale { display: flex; align-items: center; gap: 0.6rem; font-size: 0.9rem; }
.scale span { width: 14rem; height: 0.7rem; border-radius: 0.2rem; }
</style>"""


# The script reruns on every click. The cache returns the results of earlier runs at once,
# including their measured solve times.
@st.cache_data(max_entries=16, show_spinner="Solving…")
def solve(problem: str, n: int, rtol: float) -> dict[str, logic.FdResult]:
    """Solve with every solver that offers this n."""
    if n > logic.MAX_N["jacobi"]:
        return {"cg": logic.run(problem, n, "cg", rtol)}
    results = logic.compare(problem, n, rtol)
    return {method: results[method] for method in figures.NAMES if method in results}


def palette() -> figures.Palette:
    """The colours for the current theme, or for the last one until the next click."""
    return figures.DARK if st.context.theme.type == "dark" else figures.LIGHT


def race(comparison: Path | None) -> dict[str, logic.Result]:
    """Show the times of all methods and the inputs below them. Return the results."""
    top = st.container()  # drawn last, because it depends on the inputs
    inputs = st.container(horizontal=True, vertical_alignment="bottom")
    problem = inputs.selectbox("Problem", PROBLEMS, key="problem", width=160)
    n = inputs.slider(
        "Grid points per side", 3, logic.MAX_N["cg"], START_N, step=4, key="n", width="stretch"
    )
    with inputs.popover("Settings"):
        rtol = st.selectbox(
            "CG and Jacobi stop at this relative residual",
            RTOLS,
            index=RTOLS.index(1e-8),
            format_func=format_rtol,
            key="rtol",
        )
        width = st.select_slider("PINN: neurons per layer", [8, 16, 32], value=16, key="width")
        steps = st.select_slider(
            "PINN: Adam steps",
            [500, 1000, 2000],
            value=1000,
            format_func="{:,}".format,
            key="steps",
        )
    start = inputs.button("Start the race", type="primary", key="race")
    st.caption(
        "CG and Jacobi run again whenever you change something. **Start the race** also trains a "
        "small PINN on this server, which can take a minute."
    )

    results: dict[str, logic.Result] = dict(solve(problem, n, rtol))
    trained = st.session_state.setdefault("trained", {})  # the PINNs of this visit, by problem
    if start:
        cfg = TrainConfig(
            problem=problem,
            width=width,
            adam_steps=steps,
            lbfgs_steps=100,
            n_int=1024,
            threads=min(4, os.cpu_count() or 1),
            log_every=100,
        )
        trained[problem] = show_training(cfg, results, top)
        st.rerun()  # draws the page again, now with the PINN

    measured_speedup = None
    if problem in trained:
        results["pinn"] = trained[problem]
    elif comparison is not None:
        saved = logic.load_saved(comparison)
        if problem in saved:
            results["pinn"] = saved[problem]
            measured_speedup = headline(configurations(comparison, problem))
    with top:
        st.title(title(results), anchor=False)
        st.markdown(introduction(results, measured_speedup))
        show_race(results, key="race-plot")
        if "pinn" in results and problem not in trained:
            st.caption(
                "CG and Jacobi just ran on this server. The PINN was trained in advance on the "
                "computer of the comparison."
            )
    for result in results.values():
        warn_if_not_converged(result)
    return results


def show_race(results: Mapping[str, logic.Result], key: str) -> None:
    waiting = {
        "jacobi": f"skipped, too slow for more than {logic.MAX_N['jacobi']} points per side",
        "pinn": "not trained yet, start the race",
    }
    times = {method: result.time_s for method, result in results.items()}
    st.plotly_chart(figures.race_plot(times, waiting, palette()), config=CHART_CONFIG, key=key)


def title(results: Mapping[str, logic.Result]) -> str:
    text = f"CG solves it in {format_time(results['cg'].time_s)}."
    if "pinn" in results:
        return f"{text} The PINN trains for {format_time(results['pinn'].time_s)}."
    if "jacobi" in results:
        return f"{text} Jacobi takes {format_time(results['jacobi'].time_s)}."
    return text


def introduction(results: Mapping[str, logic.Result], measured_speedup: str | None = None) -> str:
    """Say what the task is and how much faster CG is.

    measured_speedup replaces the times in results if they come from different computers.
    """
    text = (
        "The task is the Poisson equation $-\\Delta u = f$ on a square. CG and Jacobi are "
        "classical solvers, written in C++. The PINN is a neural network that learns the solution "
        "in PyTorch."
    )
    if "pinn" not in results:
        return text
    if measured_speedup is not None:
        return f"{text} Measured on one computer: {measured_speedup}"
    cg, pinn = results["cg"], results["pinn"]
    return f"{text} {verdict(cg.error_max, pinn.error_max, cg.time_s, pinn.time_s)}"


def verdict(cg_error: float, pinn_error: float, cg_time: float, pinn_time: float) -> str:
    """Compare the largest errors and the times of CG and the PINN."""
    speedup = f"**{one_digit(pinn_time / cg_time)} times faster**"
    if pinn_error > 1000 * cg_error:  # poly, where CG has almost no error
        return f"Here the PINN is far less accurate, and CG is about {speedup}."
    ratio = pinn_error / cg_error
    if ratio > 2:
        return (
            f"Here the largest error of the PINN is about {one_digit(ratio)} times larger, and CG "
            f"is about {speedup}."
        )
    if ratio < 0.5:
        return (
            f"Here the largest error of the PINN is about {one_digit(1 / ratio)} times smaller, "
            f"but CG is about {speedup}."
        )
    return f"Here both are about equally accurate, but CG is about {speedup}."


def one_digit(number: float) -> str:
    """Round to one digit, because a single measurement is not more exact than that."""
    return f"{float(f'{number:.1g}'):,.0f}"


def show_training(
    cfg: TrainConfig, solved: Mapping[str, logic.Result], top: st.delta_generator.DeltaGenerator
) -> logic.PinnResult:
    """Train a PINN. Its bar in the race grows, and the loss and the solution are redrawn."""
    with top:
        st.title(f"{title({'cg': solved['cg']})} The PINN is still training.", anchor=False)
        st.markdown(introduction(solved))
        lanes = st.empty()
    area = st.empty()
    with area.container():
        bar = st.progress(0.0)
        left, right = (column.empty() for column in st.columns(2))
    for update in logic.train_streaming(cfg):
        optimiser = {"adam": "Adam", "lbfgs": "L-BFGS"}[update.phase]
        bar.progress(
            update.step / update.total, f"{optimiser}, step {update.step:,} of {update.total:,}"
        )
        with lanes:
            show_race({**solved, "pinn": update.result}, key=f"race-plot-{update.step}")
        loss = figures.loss_plot(update.result.loss_history, update.total, palette())
        left.plotly_chart(loss, config=CHART_CONFIG, key=f"loss-{update.step}")
        solution = figures.heatmap(update.result, palette())
        right.plotly_chart(solution, config=CHART_CONFIG, key=f"solution-{update.step}")
    area.empty()
    return update.result


def errors(results: Mapping[str, logic.Result]) -> None:
    st.header("Where each method is wrong", anchor=False)
    maps = figures.error_maps(list(results.values()), palette())
    # Always three columns, so that the maps do not change their size.
    for column, method, figure in zip(st.columns(3), results, maps, strict=False):
        column.plotly_chart(figure, config=CHART_CONFIG, key=f"error-{method}")
    largest = max(float(result.error.max()) for result in results.values())
    show_scale(palette().error, largest, "error |u − u_exact|, the same colours in every map")
    if results["cg"].problem == "poly":
        text = (
            "The 5-point stencil is exact for poly, so CG and Jacobi only have the error that is "
            "left when they stop, plus round-off."
        )
    else:
        text = (
            "CG and Jacobi solve the same equations. If both stop late enough, their maps look the "
            "same, and the error that is left comes from replacing −Δu by the 5-point stencil. It "
            "shrinks like h²."
        )
    pinn = results.get("pinn")
    if isinstance(pinn, logic.PinnResult):
        text += (
            f" The PINN has {pinn.n_params:,} weights. Once trained, it needs "
            f"{format_time(pinn.t_infer_s)} for the whole grid, but a new problem needs a new "
            "training."
        )
    st.caption(text)


def show_scale(scale: Sequence[str], largest: float, label: str) -> None:
    """Show the colour range that a row of maps shares."""
    gradient = f"linear-gradient(90deg, {', '.join(scale)})"
    st.html(
        f"<div class='scale'>0 <span style='background: {gradient}'></span> {largest:.1e} &nbsp; "
        f"{label}</div>"
    )


@st.fragment  # another method or field redraws the surface, not the whole page
def surface(results: Mapping[str, logic.Result]) -> None:
    st.header("The solution in 3D", anchor=False)
    inputs = st.container(horizontal=True, vertical_alignment="bottom")
    field = inputs.segmented_control(
        "Height",
        ["u", "error"],
        default="u",
        format_func={"u": "Solution", "error": "Error"}.get,
        key="surface-field",
    )
    method = inputs.segmented_control(
        "Method", list(results), default="cg", format_func=figures.NAMES.get, key="surface-method"
    )
    # A second click on a choice removes it.
    result = results.get(method or "cg", results["cg"])
    phone = "Mobi" in st.context.headers.get("User-Agent", "")
    figure = figures.surface(result, field or "u", phone)
    st.plotly_chart(figure, config=SURFACE_CONFIG, key="surface", theme=None)
    st.caption("Drag to turn it. The lines join points of equal height, like on a hiking map.")


def solvers(results: Mapping[str, logic.Result], rtol: float) -> None:
    """Show how CG and Jacobi converge."""
    st.header("Why CG beats Jacobi", anchor=False)
    solved = [result for result in results.values() if isinstance(result, logic.FdResult)]
    counts = " ".join(
        f"{figures.NAMES[r.method]} needs {r.iterations:,} iteration{'s' * (r.iterations != 1)}."
        for r in solved
    )
    if solved[0].problem == "sine":
        reason = "For sine, the first direction that CG tries already points to the solution."
    else:
        reason = (
            "When the grid has twice as many points per side, Jacobi needs about 4 times as many "
            "iterations, CG only about twice as many."
        )
    st.markdown(f"{counts} {reason}")
    if len(solved) == 1:
        st.info(
            f"Choose at most {logic.MAX_N['jacobi']} points per side to compare it with Jacobi."
        )
        return
    st.plotly_chart(figures.residual_plot(solved, palette()), config=CHART_CONFIG, key="residuals")
    first = solved[0]
    animation(solved, key=f"frame-{first.problem}-{len(first.x) - 2}-{rtol}")


@st.fragment  # moving the slider redraws the two maps, not the whole page
def animation(solved: Sequence[logic.FdResult], key: str) -> None:
    # The slower solver sets the range. The other one keeps its last frame once it is done.
    slowest = max(solved, key=lambda result: result.iterations)
    iterations = [iteration for iteration, _ in slowest.frames]
    fastest = min(result.iterations for result in solved)
    iteration = st.select_slider(
        "Watch both solvers after this many iterations",
        iterations,
        # Start where the faster solver has just finished and the other is still far away.
        value=next(iteration for iteration in iterations if iteration >= fastest),
        format_func="{:,}".format,
        key=key,
    )
    maps = figures.frame_maps(solved, iteration, palette())
    for column, result, figure in zip(st.columns(2), solved, maps, strict=True):
        column.plotly_chart(figure, config=CHART_CONFIG, key=f"{key}-{result.method}")
    largest = max(float(result.u.max()) for result in solved)
    show_scale(palette().solution, largest, "solution u, the same colours in both maps")


def measured(comparison: Path, problem: str) -> None:
    """Show the runs of experiments/m4.toml for one problem."""
    st.header("Error against time", anchor=False)
    problems = set(logic.load_runs(comparison)["problem"])
    if problem not in problems:
        names = " or ".join(sorted(problems))
        st.info(f"The comparison was not measured for {problem}. Choose {names} at the top.")
        return
    configs = configurations(comparison, problem)
    st.markdown(headline(configs))
    st.plotly_chart(
        figures.error_vs_time(configs, palette()), config=CHART_CONFIG, key="error-vs-time"
    )
    st.caption(
        "Time is setup, solve and reconstruction for finite differences, and training for the "
        "PINN, on the same CPU. Bars reach from the best to the worst seed."
    )


def configurations(comparison: Path, problem: str) -> pd.DataFrame:
    runs = logic.load_runs(comparison)
    return summarise(runs[runs["problem"] == problem])


def headline(configs: pd.DataFrame) -> str:
    """Say how much faster finite differences are at the error of the best PINN."""
    pinn = best_pinn(configs)
    fd = matching_fd(configs, pinn["error"])
    text = f"The best PINN reaches an error of {pinn['error']:.1e} in {pinn['cost_s']:.3g} s."
    if fd is None:
        return f"{text} No finite-difference run is as accurate."
    speedup = float(f"{pinn['cost_s'] / fd['cost_s']:.2g}")  # the times have no more digits
    return (
        f"{text} {figures.NAMES[fd['method']]} with {fd['nx']} points per side is at least as "
        f"accurate and **{speedup:,.0f} times faster**."
    )


def format_rtol(rtol: float) -> str:
    return f"{rtol:.0e}".replace("e-0", "e-")  # 1e-8 instead of 1e-08


def warn_if_not_converged(result: logic.Result) -> None:
    if isinstance(result, logic.FdResult) and not result.converged:
        name = figures.NAMES[result.method]
        st.warning(f"{name} did not converge within {result.iterations:,} iterations.")


def main(results: Path) -> None:
    """Draw the page. results is the directory results/ of the repository."""
    st.set_page_config(page_title="Poisson solver explorer", layout="wide")
    st.html(STYLE)
    comparison = logic.latest_comparison(results)
    shown = race(comparison)
    errors(shown)
    surface(shown)
    solvers(shown, st.session_state.rtol)
    if comparison is not None:
        measured(comparison, shown["cg"].problem)
