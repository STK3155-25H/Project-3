# ===========================================================
# architecture_experiment.py
# Sweep over PINN architectures and save final loss as CSV
# ===========================================================

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import tensorflow as tf
from Code.src.pinn_solver import HeatPINN
from Code.src.utils import create_directory

# ------------------------------------------------------------------
# Experiment parameters
# ------------------------------------------------------------------
T = 0.5
bc_left = 0.0
bc_right = 0.0
activation = 'tanh'
n_epochs = 1000      # Reduce for quicker experiment
n_interior = 1000
n_bc = 200
n_ic = 200
verbose = False      # Turn off tqdm printing for batch runs

nx = 50              # Number of spatial points for prediction (not critical here)

# Grid of architectures to test
layer_options = [1, 2, 3, 4, 5, 6, 7]        # Number of hidden layers
nodes_options = [50, 100, 150]   # Number of neurons per hidden layer

# ------------------------------------------------------------------
# Storage for results
# ------------------------------------------------------------------
results = []

# ------------------------------------------------------------------
# Main sweep loop
# ------------------------------------------------------------------
for n_layers in layer_options:
    for n_nodes in nodes_options:
        # Build layers list: input layer + hidden layers + output layer
        layers = [2] + [n_nodes]*n_layers + [1]

        print(f"Training PINN: {n_layers} layers × {n_nodes} nodes/layer")

        pinn = HeatPINN(T=T, bc_left=bc_left, bc_right=bc_right,
                        layers=layers, activation=activation)

        pinn.train(n_epochs=n_epochs, n_interior=n_interior,
                   n_bc=n_bc, n_ic=n_ic, lr=1e-3, verbose=verbose)

        # Compute loss on a small interior batch as estimate
        X_test = pinn._sample_interior(500)
        residual = pinn._pde_residual(X_test)
        loss_est = tf.reduce_mean(tf.square(residual)).numpy()

        results.append({
            "n_layers": n_layers,
            "n_nodes": n_nodes,
            "loss": loss_est
        })

        print(f" → Loss estimate: {loss_est:.3e}")

# ------------------------------------------------------------------
# Convert to DataFrame and save CSV
# ------------------------------------------------------------------
df = pd.DataFrame(results)

output_dir = Path(__file__).resolve().parents[1] / "outputs"
create_directory(output_dir)

csv_path = output_dir / "pinn_loss_heatmap.csv"
df.to_csv(csv_path, index=False)

print("\nArchitecture sweep completed.")
print(f" → CSV saved → {csv_path}")
print(f" → Columns: {list(df.columns)}")
