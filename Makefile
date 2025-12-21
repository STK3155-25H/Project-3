.PHONY: all bc_weight complexity pinn_vs_euler sampling stokes clean

PYTHON := python3

all: bc_weight complexity pinn_vs_euler sampling stokes

bc_weight:
	@echo "Running BC Weight experiment..."
	$(PYTHON) Code/bc_weight.py

complexity:
	@echo "Running Complexity Analysis experiment..."
	$(PYTHON) Code/complexity_analysis.py

pinn_vs_euler:
	@echo "Running PINN vs Euler experiment..."
	$(PYTHON) Code/pinn_vs_euler.py

sampling:
	@echo "Running Sampling Strategy experiment..."
	$(PYTHON) Code/sampling_strategy.py

stokes:
	@echo "Running Navier-Stokes experiment..."
	$(PYTHON) Code/test_stokes.py

clean:
	@echo "Cleaning output directory..."
	rm -rf output
