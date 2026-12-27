# Experiment design

This page fixes the rules of the comparison before any of its runs. The runs are listed in
[`experiments/m4.toml`](../experiments/m4.toml).

**Question:** how much wall-clock time does each method need to solve one Poisson problem from scratch, and how accurate
is the result?

There is no single target error or time budget. Every method runs at several sizes, which gives a curve of error against
time. Both questions can be read from it: the time to reach a given error, and the error after a given time.

## Metric: relative L2 error

The error is measured against the exact solution, not against the other method:

    relative error = ‖u − u_exact‖ / ‖u_exact‖,   with ‖v‖ = sqrt(hx hy Σ v²) over the interior points

This is the norm of `norm_l2` in C++ and `l2_error_h` in Python. Both programs write the absolute error as `error_l2`.
The division happens when the results are collected. For `sine`, ‖u_exact‖ is 0.5 on every grid used here.

**Evaluation grid.** Each FD run is measured on its own grid, because that is where it has values. Every PINN is
measured on the 63 × 63 grid. The only points that all grids share are those of the 15 × 15 grid. On a finer common
grid, the coarse FD solutions would have to be interpolated, which adds an error that does not come from the solver. The
results stay comparable because the norm hardly depends on the grid: for trained networks, the relative error on grids
from 15 × 15 to 511 × 511 differed by less than 1 %.

This favours FD a little. Between its grid points it has no values, while the PINN can be evaluated anywhere.

## Cost: wall-clock time on the same CPU

| Method | Time that counts | Keys in `summary.json` |
|---|---|---|
| FD | setup, solve and reconstruction | `t_setup_s` + `t_solve_s` + `t_reconstruct_s` |
| PINN | training | `t_train_s` |
| PINN, reported separately | evaluating the trained network on the grid | `t_infer_s` |

- **Training counts.** The network learns one problem with one right-hand side. For another one, it has to be trained
  again, just as FD has to solve again. Showing only the inference time would hide nearly all of the work.
- **FD setup counts**, because the training time also contains its setup: drawing the points and building the network.
- **Not counted for either:** starting the program, computing errors and writing files.
- **Not counted, but stated:** the search for good PINN settings. They come from an earlier sweep on `sine`, so the PINN
  starts with an advantage there.

**Threads.** The PINN and "CG + OpenMP" both use 4 threads. That is the comparison with equal resources. Jacobi and CG
with one thread are shown as references. The solver uses only one thread below 250,000 interior points, so CG + OpenMP
differs from CG only at n = 511 and n = 1023.

**Stopping.** FD always solves to a relative residual of 1e-10, far below its discretisation error. That costs FD some
time that it would not need for the same error, so it favours the PINN.

**Precision.** FD uses float64. The PINN trains in float32, the default of `pinn-train`.

## Problems

| Problem | u | Role |
|---|---|---|
| `sine` | sin(πx) sin(πy) | easy for both methods |
| `mixed` | x(1−x) y(1−y) + sin(2πx) sin(2πy) / 160 | harder for both methods |

**`sine` alone would be misleading.** Its right-hand side is an eigenvector of the 5-point stencil, so CG is done after
1 to 19 iterations on these grids. On most problems it needs hundreds. Jacobi gains nothing from this.

**`poly` cannot be used.** The stencil has no discretisation error for it, so the FD error is about 1e-14 on every grid
and there is no curve to show.

**`mixed` avoids both.** Its smooth part, `poly`, makes CG work: about 2,080 iterations at n = 1023. Its
second part gives FD an error that shrinks like h². It also tests the PINN for spectral bias, the tendency of networks
to learn low frequencies first. A PINN that learns only the smooth part ends at a relative error of about 0.093.

**The size of u matters for the PINN**, though not for FD, which is linear. The hard boundary condition multiplies the
network by x(1−x) y(1−y), so for the smooth part of `mixed` the network has to be about 1. With the same problem times
16, it has to be about 16. In trials, 4 of 6 trainings then got stuck: the last layers reached 16 by saturating, their
output became the same everywhere, and the second part was never learned. At the size used here, none of 6 got stuck.
This choice favours the PINN, and it shows that a PINN needs a well-scaled problem.

A sum of two sines would look like the obvious choice, but it is a sum of two eigenvectors, and CG would again need only
a few iterations.

## Repetitions

| | Runs per configuration | Reported time | Reported error |
|---|---|---|---|
| FD | 5 | median | the same in every run, up to round-off |
| PINN | seeds 0, 1 and 2 | median | median, with bars from the smallest to the largest |

The seed sets the initial weights and the training points. The bars show the full range because a standard deviation
says little for 3 values and can reach below 0, which a log axis cannot show.

Every run is reported, including failed ones. Neither the best seed nor the best moment of the training is picked.

To compare single numbers, take the PINN configuration with the smallest median error, and the smallest FD grid that is
at least as accurate. If no FD grid is, the report says so and does not extrapolate.

## Hardware and pinning

All runs use the same laptop: Intel Core Ultra 7 255H with 6 performance, 8 efficiency and 2 low-power cores, without
hyper-threading. No GPU is used, so the results say nothing about a PINN on a GPU.

- `OMP_PROC_BIND=close` and `OMP_PLACES=cores`, as in the thread sweep (`scripts/sweep_threads.sh`). Up to 6 threads
  then run on performance cores only, one per core. This holds for PyTorch too, because it also uses OpenMP.
- One run at a time, with other programs closed and the laptop plugged in.
- `release` preset. `scripts/capture_env.sh` records the machine, compiler and load next to the results.

Times from earlier PINN sweeps are not reused. Several trainings ran at once there and slowed each other down.
