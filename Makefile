# To continue experiments from another day: make experiments OUT=results/<machine>/<date>/m4

.PHONY: help experiments data-needs figures app-data

# The newest ones. With results from several machines, name the file: make figures RESULTS=...
CONVERGENCE ?= $(lastword $(sort $(wildcard results/*/*/convergence/convergence.csv)))
RESULTS ?= $(lastword $(sort $(wildcard results/*/*/m4/results.csv)))
COLLOCATION ?= $(lastword $(sort $(wildcard results/*/*/collocation/results.csv)))
OBSERVATIONS ?= $(lastword $(sort $(wildcard results/*/*/observations/results.csv)))

# First, so that make without a target does not start the experiments.
help:
	@echo "make experiments   run everything in experiments/m4.toml: hours, on a quiet machine"
	@echo "make data-needs    run experiments/collocation.toml and observations.toml: about 2 hours"
	@echo "make figures       draw the figures again from the CSV files in results/: seconds"
	@echo "make app-data      save the trained PINNs of make experiments for the app: seconds"

experiments:
	uv run --project python scripts/run_experiments.py $(if $(OUT),--out-dir "$(OUT)")

# Only the errors matter here, not the times, so the machine does not have to be quiet.
data-needs:
	uv run --project python scripts/run_experiments.py --config experiments/observations.toml
	uv run --project python scripts/run_experiments.py --config experiments/collocation.toml

# $(call draw,results.csv,script,image,target that makes the results)
draw = $(if $(1),uv run --project python scripts/$(2) "$(dir $(1))" --out docs/images/$(3),\
	@echo "No results for docs/images/$(3) yet: make $(4)")

# Without the figures of scripts/plot_pinn.py: they need raw/, which is not in git.
figures:
	uv run scripts/plot_convergence.py "$(dir $(CONVERGENCE))" --out docs/images/convergence.png
	$(call draw,$(RESULTS),plot_error_vs_time.py,error_vs_time.png,experiments)
	$(call draw,$(COLLOCATION),plot_collocation.py,collocation.png,data-needs)
	$(call draw,$(OBSERVATIONS),plot_observations.py,observations.png,data-needs)

# Only on the machine that ran the experiments, because it needs raw/. Commit the result.
app-data:
	$(if $(RESULTS),,$(error no results yet: make experiments))
	uv run --project python scripts/export_app_runs.py "$(dir $(RESULTS))"
