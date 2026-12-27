# To continue experiments from another day: make experiments OUT=results/<machine>/<date>/m4

.PHONY: help experiments figures

# The newest ones. With results from several machines, name the file: make figures RESULTS=...
CONVERGENCE ?= $(lastword $(sort $(wildcard results/*/*/convergence/convergence.csv)))
RESULTS ?= $(lastword $(sort $(wildcard results/*/*/m4/results.csv)))

# First, so that make without a target does not start the experiments.
help:
	@echo "make experiments   run everything in experiments/m4.toml: hours, on a quiet machine"
	@echo "make figures       draw the figures again from the CSV files in results/: seconds"

experiments:
	uv run --project python scripts/run_experiments.py $(if $(OUT),--out-dir "$(OUT)")

# Without the figures of scripts/plot_pinn.py: they need raw/, which is not in git.
figures:
	uv run scripts/plot_convergence.py "$(dir $(CONVERGENCE))" --out docs/images/convergence.png
ifeq ($(RESULTS),)
	@echo "No results/*/*/m4/results.csv yet, so no docs/images/error_vs_time.png: make experiments"
else
	uv run --project python scripts/plot_error_vs_time.py "$(dir $(RESULTS))" --out docs/images/error_vs_time.png
endif
