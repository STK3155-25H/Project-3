# ===========================================================
# run_pinn.py
# Train PINN solver and save snapshots as CSV
# ===========================================================

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from Code.src.pinn_solver import HeatPINN
from Code.src.utils import create_directory

# ------------------------------------------------------------------
# Simulation and PINN parameters
# ------------------------------------------------------------------
nx = 201
T = 0.5
times_wanted = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]

layers = [2, 50, 50, 50, 1]
activation = 'tanh'

# ------------------------------------------------------------------
# Create PINN instance and train
# ------------------------------------------------------------------
pinn = HeatPINN(T=T, bc_left=0.0, bc_right=0.0,
                layers=layers, activation=activation)

print("Training PINN...")
pinn.train(n_epochs=2000, n_interior=2000, n_bc=200, n_ic=200, lr=1e-3, verbose=True)

# ------------------------------------------------------------------
# Predict solution at requested times
# ------------------------------------------------------------------
x = np.linspace(0, 1, nx)
u_pred = pinn.predict(x, np.array(times_wanted))

# ------------------------------------------------------------------
# Save CSV
# ------------------------------------------------------------------
data = {'x': x}
for i, t in enumerate(times_wanted):
    col_name = f"u{int(round(t*100)):03d}"
    data[col_name] = u_pred[i]

df = pd.DataFrame(data)

output_dir = Path(__file__).resolve().parents[1] / "outputs"
create_directory(output_dir)
csv_path = output_dir / "pinn_solution.csv"
df.to_csv(csv_path, index=False)

print("\nPINN solution snapshots saved successfully:")
print(f" → File location : {csv_path}")
print(f" → Columns       : {list(df.columns)}")
