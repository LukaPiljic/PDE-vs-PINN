"""Trains a PINN, first with Adam and then with L-BFGS.

Adam copes with the rough start far from a minimum. L-BFGS estimates the curvature from the last
gradients, which makes it much faster close to a minimum. It needs a smooth loss that does not
change between steps, so the points stay fixed in this phase.
"""

import time
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from pdepinn.losses import Batch, total_loss
from pdepinn.model import build_model
from pdepinn.problems import make_problem
from pdepinn.sampling import sample_boundary, sample_interior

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
    n_int: int = 4096
    n_bc_per_edge: int = 128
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
    phase: list[str] = field(default_factory=list)  # "adam" or "lbfgs"
    wall_s: list[float] = field(default_factory=list)  # seconds since the call of train


def train(cfg: TrainConfig) -> tuple[nn.Module, History]:
    """Train a new network. Every log_every steps and after each phase, log the losses."""
    start = time.perf_counter()
    if cfg.dtype not in _DTYPES:
        raise ValueError(f"unknown dtype {cfg.dtype!r}, expected one of {sorted(_DTYPES)}")
    if cfg.log_every < 1:
        raise ValueError(f"log_every must be at least 1, got {cfg.log_every}")
    if cfg.threads is not None:
        torch.set_num_threads(cfg.threads)

    dtype = _DTYPES[cfg.dtype]
    problem = make_problem(cfg.problem)
    model = build_model(cfg.bc, cfg.width, cfg.depth, cfg.seed).to(cfg.device, dtype)
    # Every set of points gets its own seed from here. With cfg.seed + 1, cfg.seed + 2, ... runs
    # with neighbouring seeds would share points.
    seeds = torch.Generator().manual_seed(cfg.seed)

    def new_batch() -> Batch:
        interior_seed, boundary_seed = torch.randint(2**31, (2,), generator=seeds).tolist()
        return Batch(
            sample_interior(cfg.n_int, cfg.sampler, interior_seed).to(cfg.device, dtype),
            sample_boundary(cfg.n_bc_per_edge, boundary_seed).to(cfg.device, dtype),
        )

    batch = new_batch()
    history = History()

    def log(step: int, phase: str) -> None:
        loss, parts = total_loss(model, batch, problem, cfg.bc, cfg.lam_bc)
        history.step.append(step)
        history.loss.append(loss.item())
        history.pde.append(parts["pde"])
        history.bc.append(parts["bc"])
        history.phase.append(phase)
        history.wall_s.append(time.perf_counter() - start)

    log(0, "adam")

    adam = torch.optim.Adam(model.parameters(), lr=cfg.adam_lr)

    def gradient() -> Tensor:
        """Compute the loss and its gradient. L-BFGS calls this several times per step."""
        model.zero_grad()
        loss, _ = total_loss(model, batch, problem, cfg.bc, cfg.lam_bc)
        loss.backward()
        return loss

    for step in range(1, cfg.adam_steps + 1):
        if cfg.resample_every and step > 1 and (step - 1) % cfg.resample_every == 0:
            batch = new_batch()
        gradient()
        adam.step()
        if step % cfg.log_every == 0 or step == cfg.adam_steps:
            log(step, "adam")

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
    done = 0
    while done < cfg.lbfgs_steps:
        steps = min(cfg.log_every, cfg.lbfgs_steps - done)
        # The default for max_eval, 1.25 per step, was made for running without a line search.
        lbfgs.param_groups[0].update(max_iter=steps, max_eval=25 * steps)
        lbfgs.step(gradient)
        done += steps
        log(cfg.adam_steps + done, "lbfgs")

    return model, history
