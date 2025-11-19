# ===========================================================
# run_explicit.py
# Run explicit solver, extract time snapshots, and export to CSV
# ===========================================================

"""
This script runs the explicit finite-difference solver for the 1D heat
equation and stores several selected time snapshots into a CSV file for
later comparison, analysis, or plotting (LaTeX / PGFPlots compatible).

Solution is obtained from:
    Code/src/explicit_solver.py  → solve_explicit()

The resulting CSV will have column naming convention:
    x, u000, u005, u010, u015, u020, u030, u050
where:
    uXYZ corresponds to u(x, t = 0.01 * XYZ)
"""

import sys
from pathlib import Path

# Ensure project root directory is included in module import path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Code.src.explicit_solver import solve_explicit
from Code.src.utils import create_directory


# ------------------------------------------------------------------
# Run explicit solver and retrieve full time evolution
# ------------------------------------------------------------------
x, t_vec, u_history = solve_explicit(nx=201, alpha=0.49, T=0.5, bc_left=0.0, bc_right=0.0)


# ------------------------------------------------------------------
# Time snapshots requested for saving and post-processing
# ------------------------------------------------------------------
times_wanted = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
snapshots = {}

print("Extracting solution snapshots at requested times:")

for t in times_wanted:
    # Find closest available time index in t_vec
    idx = np.argmin(np.abs(t_vec - t))

    # Store solution vector at this time step
    snapshots[t] = u_history[idx]

    print(f" • Requested t = {t:.3f} → matched t = {t_vec[idx]:.5f} at index {idx}")


# ------------------------------------------------------------------
# Assemble data dictionary with PGFPlots-friendly labels
# ------------------------------------------------------------------
data = {'x': x}

for t in times_wanted:
    # Convert time to a compact column label, e.g. t=0.05 → u005
    col_name = f"u{int(round(t * 100)):03d}"
    data[col_name] = snapshots[t]


# ------------------------------------------------------------------
# Convert to DataFrame and export to CSV
# ------------------------------------------------------------------
df = pd.DataFrame(data)

output_dir = Path(__file__).resolve().parents[1] / "outputs"
create_directory(output_dir)

csv_path = output_dir / "explicit_solution.csv"
df.to_csv(csv_path, index=False)


# ------------------------------------------------------------------
# Final confirmation message
# ------------------------------------------------------------------
print("\nExplicit solver data successfully saved.")
print(f" → File location : {csv_path}")
print(f" → Columns       : {list(df.columns)}")
