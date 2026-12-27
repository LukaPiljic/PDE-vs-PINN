# Finite differences and a PINN on the Poisson equation

> **Draft.** Every **[?]** is a number that the final runs still have to provide. The sentences around them were written
> after small test runs, so check that they still hold. Then delete this note.

## Abstract

Physics-informed neural networks (PINNs) can solve partial differential equations without a grid, but it is often
unclear what that costs compared with a classical solver. This report compares a PINN in PyTorch with a
finite-difference solver in C++ on the 2D Poisson equation, by error and by wall-clock time on the same CPU. To be as
accurate as the best PINN, Conjugate Gradient needs **[?]** ms on the main test problem, while training that PINN takes
**[?]** s, about **[?]** times as long. The picture changes when the boundary values are unknown and u is only measured
at 50 noisy points: the finite-difference solver cannot be used as it is, and at 1 % noise the equation makes the
network **[?]** times more accurate than a plain regression. A PINN is therefore a poor replacement for a classical
solver on a simple forward problem, and its value lies in combining an equation with measured data.

## The problem and both methods

Both methods solve −Δu = f on the unit square with u = g on the boundary. The exact solution of every test problem is
known, so all errors below are errors against it. [theory.md](theory.md) covers the theory.

**Finite differences (FD).** The 5-point stencil replaces the Laplacian on a grid of n × n interior points. The result
is a linear system, which Jacobi or Conjugate Gradient (CG) solves without storing the matrix. The error shrinks like
h², where h = 1/(n + 1) is the grid spacing. Jacobi needs a number of iterations that grows like n², CG only like n, and
[the README](../README.md#results) shows both. The solver is written in C++20. With OpenMP it can use several threads,
which it does from 250,000 interior points on, because the threads cost more time than they save on smaller grids.

**Physics-informed neural network (PINN).** A small network N with tanh activations takes a point (x, y) and returns one
number. It is multiplied by a function that is 0 on the boundary:

    u(x, y) = x(1−x) y(1−y) · N(x, y)

All test problems have g = 0, so u satisfies the boundary condition exactly, whatever the weights are. Training makes
the mean of (−Δu − f)² small at a fixed set of points inside the square. Automatic differentiation provides Δu. The
first part of the training uses Adam, which copes with the rough start, and the second part uses L-BFGS, which is faster
close to a minimum.

The two methods also produce different things. FD gives values at grid points, and another grid means solving again. The
PINN gives a function that can be evaluated anywhere. Both have to start again for a new f.

## Experimental setup

[experiments.md](experiments.md) lists all rules with their reasons. They were fixed before the runs. In short:

- **Error:** the relative L2 error against the exact solution.
- **Time:** wall-clock time on the same laptop CPU. It covers setup, solve and reconstruction for FD, and training for
  the PINN.
- **Threads:** the PINN and "CG + OpenMP" use 4. Jacobi and CG are also shown with 1.
- **Repetitions:** the median of 5 runs for FD, and of 3 seeds for the PINN, with bars from the best to the worst seed.
- **Problems:** `mixed` is the main one. On `sine`, CG needs at most 19 iterations, because the right-hand side is an
  eigenvector of the stencil. That makes FD look better than it usually is.

## Results

### Error against time

![Relative error against wall-clock time for all methods, on both problems](images/error_vs_time.png)

| | `mixed` | `sine` |
|---|---|---|
| Most accurate PINN: width, points, steps | **[?]** | **[?]** |
| Its error | **[?]** | **[?]** |
| Its training time | **[?]** s | **[?]** s |
| Smallest FD grid that is at least as accurate | **[?]** | **[?]** |
| Its error | **[?]** | **[?]** |
| Its time | **[?]** ms | **[?]** ms |
| **Training time / FD time** | **[?]** | **[?]** |

At the same accuracy, FD is faster by orders of magnitude on both problems. Even Jacobi, the slowest FD method here,
reaches the error of the best PINN on `mixed` in **[?]** s, so the gap does not depend on a clever linear solver.

FD can also go further. A finer grid makes its error smaller at a predictable rate, down to **[?]** at n = 1023 on
`mixed`. The PINN has no such rate. Training for 22,000 instead of 5,500 steps takes about **[?]** times as long and
makes the error only **[?]** times smaller. The seed alone changes the error by a factor of up to **[?]**.

One time is in favour of the PINN: evaluating the trained network on the 63 × 63 grid takes only **[?]** ms, while CG
needs **[?]** ms to solve `mixed` on that grid. This rarely makes up for the training. It pays off only if the same
solution is needed on very many grids, and even then one fine FD solution could be interpolated instead. For a new f,
the training starts again.

### Where the PINN is wrong

![Error of the PINN on sine for three seeds](images/pinn_error.png)

These three networks come from an earlier sweep on `sine`, with width 50, 4096 points and the absolute error on a
63 × 63 grid. The error has no structure that belongs to the problem. It forms patches whose places change
with the seed. The error of FD on the same problem is smooth and has the shape of u itself, with its maximum in
the centre. It is a property of the method and can be predicted, while the error of the PINN is what the training left
over.

### How many points the PINN needs

![Relative error against the number of interior points, for Sobol and uniform points](images/collocation.png)

Here a network of width 20 was trained on the equation alone, with 64 to 16,384 points.

With few points, it matters where they are. At 64 points, Sobol points, which cover the square evenly, give an error
**[?]** times smaller than uniform random ones on `mixed` and **[?]** times smaller on `sine`. Uniform points leave
larger gaps, in which nothing tells the network about the equation.

From about **[?]** points on, the error hardly changes and both kinds are equally good. The rest of the error then comes
from the network or its training, and more points only make each step slower.

### Sparse, noisy observations

![Relative error against the noise, with and without the equation](images/observations.png)

This is a different task. The boundary values are unknown, so the equation has infinitely many solutions, and the FD
solver cannot be used as it is. Instead, `sine` is observed at 50 random points with Gaussian noise. One network learns
from these observations only, which is a plain regression. The other one also has to satisfy the equation. Everything
else is the same, and there are 5 seeds. The largest value of u is 1, so a noise of 0.01 is 1 % of it.

A regression that is trained for long starts to fit the noise. Stopping early is the usual remedy, so both networks are
also shown after 1,000 steps. The fair comparison is with the better of the two regressions:

| Noise | Better regression | With the equation, 5,500 steps |
|---|---|---|
| 0 | **[?]** | **[?]** |
| 0.01 | **[?]** | **[?]** |
| 0.05 | **[?]** | **[?]** |
| 0.1 | **[?]** | **[?]** |
| 0.2 | **[?]** | **[?]** |

With little noise, the equation helps a lot. It fills in what happens between the 50 points, which the regression has to
guess. With more noise the advantage shrinks, and from a noise of about **[?]** on, a regression that stops early is
about as good. A likely reason is that the boundary values are known only through the observations. The equation cannot
correct them, so their error spreads into the solution.

So the equation does regularise noisy data: compared with the regression after the same 5,500 steps, the error at a
noise of 0.1 is **[?]** times smaller. But a much simpler remedy can do the same when the noise is large.

## Discussion

### Where FD wins

The main problem is what classical solvers were made for: smooth, on a square, with f and the boundary values known, and
to be solved once. FD turns it into one linear system. At n = 127, CG solves that system with fewer than 300 iterations,
and each one costs a few operations per grid point. Training has to solve a nonlinear optimisation problem instead. It
takes thousands of steps, and each one computes second derivatives of the network and their gradient at every point.

FD is also easier to trust. Its error shrinks like h² and can be estimated from two grids. The error of a PINN depends
on the seed, the scaling of the problem and the length of the training, and a small loss does not say how small the
error is.

This agrees with a systematic comparison of PINNs and the finite element method on several equations, in which the PINNs
were not better in solution time or accuracy, but sometimes faster to evaluate [1]. Results that say otherwise deserve a
close look: a review of machine learning for fluid-related equations found that 79 % of the papers that claim to beat a
standard method had compared with a weak baseline [2].

### Where a PINN is worth it

**Measured here: equation and data together.** Adding observations to the PINN took one more term in the loss. The same
training then solved a problem that the FD solver cannot solve as it is, and at low noise it was clearly better than the
data alone.

**Not measured here, but reported by others:**

- **Inverse problems.** An unknown coefficient of the equation can be trained together with the weights, from
  measurements of u [3].
- **Irregular geometry.** The PINN needs only points inside the domain and no mesh, which makes complex shapes easier
  [4]. The same authors state that classical methods are better in low dimensions on simple shapes, which is the case
  here.
- **High dimension.** A grid with 100 points per direction has 10⁴ points in 2D and 10²⁰ in 10D. Random points avoid
  this, and PINNs have been trained in up to 100,000 dimensions [5].

What these have in common is that the grid, or complete data, is missing. Where both are available, as here, FD is the
better choice.

## Limitations

**These favour the PINN, so the real gap may be larger:**

- The search for good PINN settings is not part of its time.
- `mixed` is scaled so that the output of the network is about 1. At 16 times this size, 4 of 6 trial trainings got
  stuck.
- FD solves to a relative residual of 1e-10, far below its discretisation error. CG has no preconditioner, and multigrid
  would need fewer iterations on fine grids.

**These favour FD, so the real gap may be smaller:**

- No GPU was used. It could speed up the training, and these results do not say by how much.
- Only fully connected tanh networks with 4 hidden layers were tried, in float32. Other networks or optimisers may be
  better.
- FD is measured only at its own grid points. Between them it would have to interpolate.

**These limit how far the results carry over:**

- Both problems are smooth, two-dimensional and on a square, which suits FD.
- Three or five seeds show that results vary, but not how often a training fails.
- All times come from one laptop.
- The noisy-data experiment uses only `sine`, which is a single smooth bump and easy for a regression too. The weight of
  the observations and the early stop at 1,000 steps come from trials in which the exact solution was known. With real
  measurements, they would have to be chosen without it.
- That experiment compares the PINN only with a regression. Classical methods can combine an equation with measurements
  too, for example by fitting the unknown boundary values of an FD solution. This was not tested.

## Reproducing the results

With the tools from the [quick start](../README.md#quick-start) and [uv](https://docs.astral.sh/uv/), on a quiet
machine:

```bash
make experiments data-needs figures
```

This builds the solver, does all runs in [`experiments/`](../experiments) and draws the figures. It takes several hours.
The results go to `results/<machine>/<date>/`, with one CSV per experiment and an `env.json` that records the CPU, the
compiler and the load. `make figures` alone draws the figures again from the CSV files and prints tables with all
numbers that are used above.

The error maps are the exception. They come from `scripts/sweep_pinn.sh` and `scripts/plot_pinn.py`.

## References

1. T. G. Grossmann, U. J. Komorowska, J. Latz, C.-B. Schönlieb. *Can physics-informed neural networks beat the finite
   element method?* IMA Journal of Applied Mathematics 89 (2024).
   [doi:10.1093/imamat/hxae011](https://doi.org/10.1093/imamat/hxae011)
2. N. McGreivy, A. Hakim. *Weak baselines and reporting biases lead to overoptimism in machine learning for
   fluid-related partial differential equations.* Nature Machine Intelligence 6 (2024).
   [doi:10.1038/s42256-024-00897-5](https://doi.org/10.1038/s42256-024-00897-5)
3. M. Raissi, P. Perdikaris, G. E. Karniadakis. *Physics-informed neural networks: A deep learning framework for solving
   forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics
   378 (2019). [doi:10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045)
4. J. Berg, K. Nyström. *A unified deep artificial neural network approach to partial differential equations in complex
   geometries.* Neurocomputing 317 (2018).
   [doi:10.1016/j.neucom.2018.06.056](https://doi.org/10.1016/j.neucom.2018.06.056)
5. Z. Hu, K. Shukla, G. E. Karniadakis, K. Kawaguchi. *Tackling the curse of dimensionality with physics-informed neural
   networks.* Neural Networks 176 (2024). [arXiv:2307.12306](https://arxiv.org/abs/2307.12306)
