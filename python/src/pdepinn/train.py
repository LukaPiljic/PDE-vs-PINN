"""Trains a PINN, first with Adam and then with L-BFGS.

Adam copes with the rough start far from a minimum. L-BFGS estimates the curvature from the last
gradients, which makes it much faster close to a minimum. It needs a smooth loss that does not
change between steps, so the points stay fixed in this phase.
"""

import math
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from pdepinn.evaluate import predict_on_grid
from pdepinn.io import FdRun
from pdepinn.losses import Batch, total_loss
from pdepinn.model import build_model
from pdepinn.problems import make_problem
from pdepinn.sampling import Observations, sample_boundary, sample_interior, sample_observations

_DTYPES = {"float32": torch.float32, "float64": torch.float64}


@dataclass
class TrainConfig:
    """All settings of a training run. The same settings give the same result on one machine."""

    problem: str = "sine"
    bc: str = "hard"
    lam_bc: float = 100.0  # weight of the boundary loss, only used if bc is "soft"
    width: int = 50
    depth: int = 4
    sampler: str = "sobol"
    n_int: int = 4096  # 0 = train without the equation, only possible with observations
    n_bc_per_edge: int = 128
    n_obs: int = 0  # observations of the exact solution at random points of an FD grid
    obs_noise: float = 0.0  # standard deviation of their noise, in the unit of u
    lam_data: float = 100.0  # weight of the data loss, only used if there are observations
    resample_every: int = 0  # Adam steps between new points, 0 = always the same points
    adam_steps: int = 5000
    adam_lr: float = 1e-3
    lbfgs_steps: int = 500
    seed: int = 0
    dtype: str = "float32"
    device: str = "cpu"
    # For the whole process. None leaves PyTorch's default, one per core, which can be much slower
    # than 4 to 8.
    threads: int | None = None
    log_every: int = 50


@dataclass
class History:
    """The losses after step updates of the weights. Step 0 is the untrained network."""

    step: list[int] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)
    pde: list[float] = field(default_factory=list)
    bc: list[float] = field(default_factory=list)
    data: list[float] = field(default_factory=list)
    phase: list[str] = field(default_factory=list)  # "adam" or "lbfgs"
    wall_s: list[float] = field(default_factory=list)  # seconds since the start of the training
    # Updates that L-BFGS really made. Fewer than asked for if round-off, or a diverged Adam phase,
    # leaves nothing to improve. The steps above are counted on, so that all runs share them.
    lbfgs_steps_done: int = 0


def _check(cfg: TrainConfig) -> None:
    """Raise ValueError for settings that nothing else rejects."""
    if cfg.dtype not in _DTYPES:
        raise ValueError(f"unknown dtype {cfg.dtype!r}, expected one of {sorted(_DTYPES)}")
    if cfg.log_every < 1:
        raise ValueError(f"log_every must be at least 1, got {cfg.log_every}")
    for name in ("n_int", "n_obs", "adam_steps", "lbfgs_steps", "resample_every"):
        if getattr(cfg, name) < 0:
            raise ValueError(f"{name} must not be negative, got {getattr(cfg, name)}")
    for name in ("lam_bc", "obs_noise", "lam_data"):
        if not 0 <= getattr(cfg, name) < math.inf:  # the comparison is also false for NaN
            raise ValueError(f"{name} must be a number from 0 upwards, got {getattr(cfg, name)}")
    if cfg.n_int == 0 and cfg.n_obs == 0:
        raise ValueError("n_int and n_obs are both 0, so there is nothing to learn from")
    try:
        torch.empty(0, device=cfg.device)
    except (AssertionError, RuntimeError) as error:  # which one depends on the PyTorch build
        raise ValueError(f"cannot use device {cfg.device!r}: {error}") from error


def train(cfg: TrainConfig, run: FdRun | None = None) -> tuple[nn.Module, History]:
    """Train a new network. Every log_every steps and after each phase, log the losses.

    run gives the grid for the observations, so it is only needed if there are any.
    """
    for update in train_steps(cfg, run):  # noqa: B007, the last one is the result
        pass
    return update


def train_steps(cfg: TrainConfig, run: FdRun | None = None) -> Iterator[tuple[nn.Module, History]]:
    """Train like train, but yield the network and its history after every log.

    Both are the same two objects every time, and the training goes on changing them. The time that
    the caller takes between two updates does not count.
    """
    start = time.perf_counter()
    _check(cfg)
    if cfg.threads is not None:
        torch.set_num_threads(cfg.threads)

    dtype = _DTYPES[cfg.dtype]
    problem = make_problem(cfg.problem)
    model = build_model(cfg.bc, cfg.width, cfg.depth, cfg.seed).to(cfg.device, dtype)
    # Every set of points gets its own seed from here. With cfg.seed + 1, cfg.seed + 2, ... runs
    # with neighbouring seeds would share points.
    seeds = torch.Generator().manual_seed(cfg.seed)

    def new_batch(observations: Observations | None = None) -> Batch:
        interior_seed, boundary_seed = torch.randint(2**31, (2,), generator=seeds).tolist()
        interior = torch.empty(0, 2)
        if cfg.n_int > 0:
            interior = sample_interior(cfg.n_int, cfg.sampler, interior_seed)
        return Batch(
            interior.to(cfg.device, dtype),
            sample_boundary(cfg.n_bc_per_edge, boundary_seed).to(cfg.device, dtype),
            observations,
        )

    batch = new_batch()
    if cfg.n_obs > 0:
        if run is None:
            raise ValueError("observations need an FD run, whose grid they are on")
        # Not run.u: its discretisation error would look like a second kind of noise.
        exact = predict_on_grid(problem.exact, run.x, run.y)
        seed = int(torch.randint(2**31, (1,), generator=seeds))
        observed = sample_observations(exact, run.x, run.y, cfg.n_obs, cfg.obs_noise, seed)
        batch = batch._replace(
            observations=Observations(*(values.to(cfg.device, dtype) for values in observed))
        )
    history = History()

    def log(step: int, phase: str) -> None:
        loss, parts = total_loss(model, batch, problem, cfg.bc, cfg.lam_bc, cfg.lam_data)
        history.step.append(step)
        history.loss.append(loss.item())
        history.pde.append(parts["pde"])
        history.bc.append(parts["bc"])
        history.data.append(parts["data"])
        history.phase.append(phase)
        history.wall_s.append(time.perf_counter() - start)

    def pause() -> Iterator[tuple[nn.Module, History]]:
        nonlocal start
        paused = time.perf_counter()
        yield model, history
        start += time.perf_counter() - paused

    log(0, "adam")
    yield from pause()

    adam = torch.optim.Adam(model.parameters(), lr=cfg.adam_lr)

    def gradient() -> Tensor:
        """Compute the loss and its gradient. L-BFGS calls this several times per step."""
        model.zero_grad()
        loss, _ = total_loss(model, batch, problem, cfg.bc, cfg.lam_bc, cfg.lam_data)
        loss.backward()
        return loss

    for step in range(1, cfg.adam_steps + 1):
        if cfg.resample_every and step > 1 and (step - 1) % cfg.resample_every == 0:
            batch = new_batch(batch.observations)
        gradient()
        adam.step()
        if step % cfg.log_every == 0 or step == cfg.adam_steps:
            log(step, "adam")
            yield from pause()

    # The tolerances are 0 because the defaults end the phase early: they are absolute, and the
    # changes of a small loss soon fall below them.
    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        tolerance_grad=0,
        tolerance_change=0,
        line_search_fn="strong_wolfe",
    )
    # One call of lbfgs.step makes max_iter steps, here as many as there are until the next log.
    # Its memory of past gradients survives from call to call.
    done = n_iter = 0
    while done < cfg.lbfgs_steps:
        steps = min(cfg.log_every, cfg.lbfgs_steps - done)
        if math.isfinite(history.loss[-1]):  # with NaN, every line search would run to its limit
            # The default for max_eval, 1.25 per step, was made for running without a line search.
            lbfgs.param_groups[0].update(max_iter=steps, max_eval=25 * steps)
            lbfgs.step(gradient)
            # n_iter also counts the last search of a stuck run, which ends with a step length of 0.
            state = lbfgs.state[next(model.parameters())]
            history.lbfgs_steps_done += state["n_iter"] - n_iter - int(state["t"] == 0)
            n_iter = state["n_iter"]
        done += steps
        log(cfg.adam_steps + done, "lbfgs")
        yield from pause()
