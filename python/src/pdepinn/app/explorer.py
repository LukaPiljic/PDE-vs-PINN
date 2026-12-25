"""The solver explorer. Only lays out widgets: logic.py solves and figures.py draws.

Run it from python/, so that Streamlit finds .streamlit/config.toml:
    uv run streamlit run src/pdepinn/app/explorer.py
"""

import streamlit as st

from pdepinn.app import figures, logic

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
    cards = st.columns(4)
    for i, (method, result) in enumerate(results.items()):
        name = figures.NAMES[method]
        cards[2 * i].metric(f"{name} iterations", f"{result.iterations:,}", border=True)
        cards[2 * i + 1].metric(f"{name} solve time", format_time(result.time_s), border=True)
        warn_if_not_converged(result)

    st.plotly_chart(
        figures.residual_plot(list(results.values())), config=CHART_CONFIG, key="residuals"
    )
    animation(results, key=f"frame-{n}-{rtol}")


def solution_tab(n: int, rtol: float, solver: str) -> None:
    problem = st.selectbox("Problem", ["sine", "poly"], key="problem", width=200)
    result = run(problem, n, solver, rtol)

    cards = st.columns(4)
    cards[0].metric("Iterations", f"{result.iterations:,}", border=True)
    cards[1].metric("Solve time", format_time(result.time_s), border=True)
    cards[2].metric("Largest error", f"{result.error_max:.2e}", border=True)
    cards[3].metric("Converged", "yes" if result.converged else "no", border=True)
    warn_if_not_converged(result)

    left, right = st.columns(2)
    left.plotly_chart(figures.heatmap(result), config=CHART_CONFIG, key="solution")
    right.plotly_chart(figures.error_map(result), config=CHART_CONFIG, key="error")
    if problem == "sine":
        st.caption("The error comes from replacing −Δu by the 5-point stencil. It shrinks like h².")
    else:
        st.caption(
            "The 5-point stencil is exact for poly, so this error is only what the solver left "
            "over, plus round-off."
        )


def format_rtol(rtol: float) -> str:
    return f"{rtol:.0e}".replace("e-0", "e-")  # 1e-8 instead of 1e-08


def format_time(seconds: float) -> str:
    return f"{seconds:.2f} s" if seconds >= 0.1 else f"{seconds * 1000:.2g} ms"


def warn_if_not_converged(result: logic.FdResult) -> None:
    if not result.converged:
        name = figures.NAMES[result.method]
        st.warning(f"{name} did not converge within {result.iterations:,} iterations.")


def main() -> None:
    st.set_page_config(page_title="Poisson solver explorer", layout="wide")
    st.title("Poisson solver explorer")
    st.markdown("−Δu = f on the unit square, solved with finite differences in C++.")
    with st.sidebar:
        sidebar()

    inputs = st.session_state.get("inputs")
    if inputs is None:
        st.info("Choose a grid size in the sidebar and press Run.")
        return
    compare_solvers, solution_and_error = st.tabs(["Compare solvers", "Solution & error"])
    with compare_solvers:
        compare_tab(inputs["n"], inputs["rtol"])
    with solution_and_error:
        solution_tab(**inputs)


main()
