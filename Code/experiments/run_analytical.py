# ===========================================================
# plot_analytical.py
# Generate and save analytical reference solution snapshots
# with configurable Dirichlet boundary conditions
# ===========================================================

"""
This script computes the analytical solution of the 1D heat equation
for several time values and exports the data to a CSV file. The output
is formatted with column names convenient for PGFPlots/TikZ usage.

Analytical solution used:
    u(x,t) = sin(πx) * exp(-π²t) + linear shift to match BCs

The resulting CSV contains columns like:
    x, u000, u005, u010, u015, u020, u030, u050
"""

import sys
from pathlib import Path

# Extend module search path to allow importing from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from Code.src.utils import create_directory, analytical_solution


# ------------------------------------------------------------------
# Configuration: spatial grid and Dirichlet boundary values
# ------------------------------------------------------------------
x = np.linspace(0, 1, 1000)   # high-resolution spatial grid
bc_left = 0.0                  # left Dirichlet BC
bc_right = 0.0                 # right Dirichlet BC

times = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]

data = {'x': x}


# ------------------------------------------------------------------
# Compute analytical solutions using the utility function
# ------------------------------------------------------------------
for t in times:
    u = analytical_solution(x, t, bc_left=bc_left, bc_right=bc_right)

    col_name = f"u{int(t*100):03d}"  # e.g., 0.05 → u005
    data[col_name] = u


# ------------------------------------------------------------------
# Convert to DataFrame and save CSV
# ------------------------------------------------------------------
df = pd.DataFrame(data)

output_dir = Path(__file__).resolve().parents[1] / "outputs"
create_directory(output_dir)

csv_path = output_dir / "analytical_solution.csv"
df.to_csv(csv_path, index=False)


# ------------------------------------------------------------------
# Confirmation message
# ------------------------------------------------------------------
print(f"[INFO] Analytical reference data successfully saved → {csv_path}")
print(f"[INFO] Columns: {list(df.columns)}")
