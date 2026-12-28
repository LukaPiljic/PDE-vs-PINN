"""The solver explorer. Only lays out widgets: logic.py solves and figures.py draws.

python/streamlit_app.py starts it.
"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from pdepinn.app import figures, logic
from pdepinn.report.comparison import best_pinn, matching_fd, summarise
from pdepinn.train import TrainConfig

RTOLS = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]
CHART_CONFIG = {"displaylogo": False}


# The script reruns on every click. The cache returns the results of earlier runs at once,
# including their measured solve times.
@st.cache_data(max_entries=32, show_spinner="Solving…")
def run(problem: str, n: int, solver: str, rtol: float) -> logic.FdResult:
    return logic.run(problem, n, solver, rtol)


@st.cache_data(max_entries=16, show_spinner="Solving with Jacobi and CG…")
def compare(problem: str, n: int, rtol: float) -> dict[str, logic.FdResult]:
    return logic.compare(problem, n, rtol)


def limit_n() -> None:
    """Lower n to the cap of the newly chosen solver."""
    st.session_state.n = min(st.session_state.n, logic.MAX_N[st.session_state.solver])


def sidebar() -> None:
    """Show the inputs. Run stores them, so the results survive the next rerun."""
    # The slider needs the chosen solver's cap, but is drawn above the solver choice.
    solver = st.session_state.get("solver", "cg")
    n = st.slider("n (interior points per side)", 3, logic.MAX_N[solver], 63, step=4, key="n")
    rtol = st.selectbox(
        "rtol (relative residual to reach)",
        RTOLS,
        index=RTOLS.index(1e-8),
        format_func=format_rtol,
    )
    solver = st.radio(
        "Solver for “Solution & error”",
        ["cg", "jacobi"],
        format_func=figures.NAMES.get,
        key="solver",
        on_change=limit_n,
        horizontal=True,
    )
    caps = [f"{figures.NAMES[name]}: n up to {cap}" for name, cap in logic.MAX_N.items()]
    st.caption("  \n".join(caps))
    if st.button("Run", type="primary", width="stretch"):
        st.session_state.inputs = {"n": n, "rtol": rtol, "solver": solver}


@st.fragment  # moving the slider redraws the two maps, not the whole page
def animation(results: dict[str, logic.FdResult], key: str) -> None:
    # The slower solver sets the range. The other one keeps its last frame once it is done.
    slowest = max(results.values(), key=lambda result: result.iterations)
    iterations = [iteration for iteration, _ in slowest.frames]
    fastest = min(result.iterations for result in results.values())
    iteration = st.select_slider(
        "Iteration",
        iterations,
        # Start where the faster solver has just finished and the other is still far away.
        value=next(iteration for iteration in iterations if iteration >= fastest),
        format_func="{:,}".format,
        key=key,
    )
    maps = figures.frame_maps(list(results.values()), iteration)
    for column, method, figure in zip(st.columns(2), results, maps, strict=True):
        column.plotly_chart(figure, config=CHART_CONFIG, key=f"{key}-{method}")


def compare_tab(n: int, rtol: float) -> None:
    if n > logic.MAX_N["jacobi"]:
        n = logic.MAX_N["jacobi"]
        st.info(f"Jacobi is limited to n = {n}, so both solvers use n = {n} in this tab.")
    results = compare("poly", n, rtol)

    st.caption(
        f"Problem poly on a {n} × {n} grid. When n doubles, Jacobi needs about 4 times as many "
        "iterations, CG only about twice as many."
    )
    cards = st.container(horizontal=True)
    for method, result in results.items():
        name = figures.NAMES[method]
        cards.metric(f"{name} iterations", f"{result.iterations:,}", border=True)
        cards.metric(f"{name} solve time", format_time(result.time_s), border=True)
        warn_if_not_converged(result)

    st.plotly_chart(
        figures.residual_plot(list(results.values())), config=CHART_CONFIG, key="residuals"
    )
    animation(results, key=f"frame-{n}-{rtol}")


def solution_tab(n: int, rtol: float, solver: str) -> None:
    problem = st.selectbox("Problem", ["sine", "poly", "mixed"], key="problem", width=200)
    result = run(problem, n, solver, rtol)

    cards = st.container(horizontal=True)
    cards.metric("Iterations", f"{result.iterations:,}", border=True)
    cards.metric("Solve time", format_time(result.time_s), border=True)
    cards.metric("Largest error", f"{result.error_max:.2e}", border=True)
    cards.metric("Converged", "yes" if result.converged else "no", border=True)
    warn_if_not_converged(result)

    left, right = st.columns(2)
    left.plotly_chart(figures.heatmap(result), config=CHART_CONFIG, key="solution")
    right.plotly_chart(figures.error_map(result), config=CHART_CONFIG, key="error")
    if problem == "poly":
        st.caption(
            "The 5-point stencil is exact for poly, so this error is only what the solver left "
            "over, plus round-off."
        )
    else:
        st.caption("The error comes from replacing −Δu by the 5-point stencil. It shrinks like h².")


def pinn_tab(results: Path) -> None:
    comparison = logic.latest_comparison(results)
    if comparison is None:
        st.info("The measured comparison is not here yet. You can train a small PINN below.")
    else:
        measured(comparison)
    st.divider()
    live_training()


def measured(comparison: Path) -> None:
    """Show the runs of experiments/m4.toml, and one trained PINN next to CG."""
    runs = logic.load_runs(comparison)
    # mixed first, because sine makes CG look better than it usually is
    problem = st.selectbox("Problem", sorted(set(runs["problem"])), key="measured", width=200)
    configs = summarise(runs[runs["problem"] == problem])
    st.plotly_chart(figures.error_vs_time(configs), config=CHART_CONFIG, key="error-vs-time")
    st.markdown(headline(configs))
    st.caption(
        "Time is setup, solve and reconstruction for finite differences, and training for the "
        "PINN, on the same CPU. Bars reach from the best to the worst seed."
    )
    saved = logic.load_saved(comparison)
    if problem in saved:
        st.subheader("The most accurate PINN next to CG")
        side_by_side(saved[problem], key="measured")


def headline(configs: pd.DataFrame) -> str:
    """Say how much faster finite differences are at the error of the best PINN."""
    pinn = best_pinn(configs)
    fd = matching_fd(configs, pinn["error"])
    text = f"The best PINN reaches an error of {pinn['error']:.1e} in {pinn['cost_s']:.3g} s."
    if fd is None:
        return f"{text} No finite-difference run is as accurate."
    speedup = float(f"{pinn['cost_s'] / fd['cost_s']:.2g}")  # the times have no more digits
    return (
        f"{text} {figures.NAMES[fd['method']]} with n = {fd['nx']} is at least as accurate and "
        f"**{speedup:,.0f} times faster**."
    )


def side_by_side(pinn: logic.PinnResult, key: str) -> None:
    """Show a PINN on the left and CG on the same grid on the right, with the same colours."""
    fd = run(pinn.problem, len(pinn.x) - 2, "cg", 1e-10)
    left, right = st.columns(2)
    cards = left.container(horizontal=True)
    cards.metric("PINN training time", format_time(pinn.time_s), border=True)
    cards.metric("PINN largest error", f"{pinn.error_max:.2e}", border=True)
    cards = right.container(horizontal=True)
    cards.metric("CG solve time", format_time(fd.time_s), border=True)
    cards.metric("CG largest error", f"{fd.error_max:.2e}", border=True)
    for field in ("u", "error"):
        maps = figures.pair_maps([pinn, fd], field)
        for column, method, figure in zip(st.columns(2), ("pinn", "cg"), maps, strict=True):
            column.plotly_chart(figure, config=CHART_CONFIG, key=f"{key}-{field}-{method}")
    st.caption(
        f"Both maps in a row have the same colour range, so a pale error map means a much smaller "
        f"error. The network has {pinn.n_params:,} weights. Evaluating it on this grid takes "
        f"{format_time(pinn.t_infer_s)}, but a new problem needs a new training."
    )


@st.fragment  # a training redraws only this part of the page
def live_training() -> None:
    st.subheader("Train a small PINN live")
    st.caption(
        "It learns −Δu = f from 1,024 points and never sees the exact solution. This runs on the "
        "server and can take a minute."
    )
    inputs = st.container(horizontal=True, vertical_alignment="bottom")
    problem = inputs.selectbox("Problem", ["sine", "poly", "mixed"], key="live-problem", width=200)
    width = inputs.select_slider("Neurons per layer", [8, 16, 32], value=16, key="live-width")
    steps = inputs.select_slider(
        "Adam steps", [500, 1000, 2000], value=1000, format_func="{:,}".format, key="live-steps"
    )
    if inputs.button("Train", type="primary", key="train"):
        cfg = TrainConfig(
            problem=problem,
            width=width,
            adam_steps=steps,
            lbfgs_steps=100,
            n_int=1024,
            threads=min(4, os.cpu_count() or 1),
            log_every=100,
        )
        st.session_state.live = show_training(cfg)
    if "live" in st.session_state:
        side_by_side(st.session_state.live, key="live")


def show_training(cfg: TrainConfig) -> logic.PinnResult:
    """Train and redraw the loss and the solution after every update. Return the last result."""
    # Without the old result, which would otherwise stay on the page below the new training.
    st.session_state.pop("live", None)
    area = st.empty()
    with area.container():
        bar = st.progress(0.0)
        left, right = (column.empty() for column in st.columns(2))
    for update in logic.train_streaming(cfg):
        optimiser = {"adam": "Adam", "lbfgs": "L-BFGS"}[update.phase]
        bar.progress(
            update.step / update.total, f"{optimiser}, step {update.step:,} of {update.total:,}"
        )
        loss = figures.loss_plot(update.result.loss_history, update.total)
        left.plotly_chart(loss, config=CHART_CONFIG, key=f"live-loss-{update.step}")
        solution = figures.heatmap(update.result)
        right.plotly_chart(solution, config=CHART_CONFIG, key=f"live-solution-{update.step}")
    area.empty()
    return update.result


def format_rtol(rtol: float) -> str:
    return f"{rtol:.0e}".replace("e-0", "e-")  # 1e-8 instead of 1e-08


def format_time(seconds: float) -> str:
    return f"{seconds:.2f} s" if seconds >= 0.0995 else f"{seconds * 1000:.2g} ms"


def warn_if_not_converged(result: logic.FdResult) -> None:
    if not result.converged:
        name = figures.NAMES[result.method]
        st.warning(f"{name} did not converge within {result.iterations:,} iterations.")


def main(results: Path) -> None:
    """Draw the page. results is the directory results/ of the repository."""
    st.set_page_config(page_title="Poisson solver explorer", layout="wide")
    st.title("Poisson solver explorer")
    st.markdown(
        "−Δu = f on the unit square, solved with finite differences in C++ and with a "
        "neural network (PINN) in PyTorch."
    )
    with st.sidebar:
        sidebar()

    inputs = st.session_state.get("inputs")
    compare_solvers, solution_and_error, pinn = st.tabs(
        ["Compare solvers", "Solution & error", "PINN vs FD"]
    )
    for tab in (compare_solvers, solution_and_error):
        if inputs is None:
            tab.info("Choose a grid size in the sidebar and press Run.")
    if inputs is not None:
        with compare_solvers:
            compare_tab(inputs["n"], inputs["rtol"])
        with solution_and_error:
            solution_tab(**inputs)
    with pinn:
        pinn_tab(results)
